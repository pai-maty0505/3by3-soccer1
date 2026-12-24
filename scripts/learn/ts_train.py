# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# Copyright (c) 2026, Tsinghua University and ByteDance Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# 3by3-soccer：清華大学の upstream/code/utils/runner.py（PPO と AMP）を、GPU の MuJoCo の学習の場（ts_env.KickEnv）で動かすように直したもの
# （2026-12-12）。学習の計算（損失・学習率の調整・左右の反転）は元のまま。直した所：
#   - wandb・複数の GPU をやめ、数字は out/train/<名前>/log.csv に書く
#   - 区切り（重み・比べ役・最適化の状態・正規化・学習率・回数）を一定の回数ごとと一定の時間ごとに保存し、止まった時に続きから始められる
#   - --play：学習せずに方策を動かし、ゴール・倒れた割合を数える
#     .venv/bin/python scripts/learn/ts_train.py --name p1a --cfg configs/kick.yaml --init upstream/code/logs/model.pth --iters 1000
"""清華大学の方策の学習を、GPU の MuJoCo で続ける（または始める）。"""
import argparse
import copy
import csv
import glob
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "upstream" / "code" / "utils"))
import ts_env  # noqa: E402
from model import ActorCritic, Discriminator, Normalizer  # noqa: E402  （upstream/code/utils/model.py、元のまま）
from buffer import ExperienceBuffer, ReplayBuffer  # noqa: E402


def discount_values(rewards, dones, values, last_values, gamma, lam):
    advantages = torch.zeros_like(rewards)
    last_advantage = torch.zeros_like(advantages[-1, ...])
    for t in reversed(range(rewards.shape[0])):
        next_nonterminal = (1.0 - dones[t, :].float()).unsqueeze(-1)
        next_values = last_values if t == rewards.shape[0] - 1 else values[t + 1, ...]
        delta = rewards[t, ...] + gamma * next_nonterminal * next_values - values[t, ...]
        advantages[t, ...] = last_advantage = delta + gamma * lam * next_nonterminal * last_advantage
    return advantages


def surrogate_loss(old_actions_log_prob, actions_log_prob, advantages, e_clip=0.2):
    ratio = torch.exp(actions_log_prob - old_actions_log_prob)
    return torch.max(-advantages * ratio, -advantages * torch.clamp(ratio, 1.0 - e_clip, 1.0 + e_clip)).mean()


def widen(old, new, n_obs, n_stack):
    """初めの重みの入力が、新しい観測より少ない時（S1：ほかのロボットの観測を足した）、足した入力の重みを 0 にして広げる。
    足した入力は、初めは方策・評価役の出力を変えない。"""
    out = {}
    for k, v in old.items():
        t = new.get(k)
        if t is None or t.shape == v.shape:
            out[k] = v
            continue
        w = torch.zeros_like(t)
        if k == "actor.0.weight":                          # 入力は（観測, 履歴の埋め込み）
            n_old = v.shape[1] - (t.shape[1] - n_obs)
            w[:, :n_old], w[:, n_obs:] = v[:, :n_old], v[:, n_old:]
        elif k == "encoder.0.weight":                      # 入力は n_stack 回分の観測を並べたもの
            n_old = v.shape[1] // n_stack
            w.view(w.shape[0], n_stack, n_obs)[:, :, :n_old] = v.view(v.shape[0], n_stack, n_old)
        elif k.startswith("critics.") and k.endswith(".0.weight"):   # 評価役の観測は後ろに足した
            w[:, :v.shape[1]] = v
        else:
            raise ValueError(f"広げ方の分からない重み：{k} {tuple(v.shape)} → {tuple(t.shape)}")
        print(f"重みを広げた：{k} {tuple(v.shape)} → {tuple(t.shape)}", flush=True)
        out[k] = w
    return out


class Runner:

    def __init__(self, a):
        self.a = a
        with open(ROOT / a.cfg, encoding="utf-8") as f:
            self.cfg = yaml.load(f.read(), Loader=yaml.FullLoader)
        cfg = self.cfg
        cfg["motion"]["motion_path"] = str(ROOT / "upstream" / "code" / "data")
        if a.envs:
            cfg["env"]["num_envs"] = a.envs
        self.device = "cuda:0"
        seed = a.seed
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.env = ts_env.StackObservationWrapper(ts_env.KickEnv(cfg, cfg["env"]["num_envs"], self.device), cfg["runner"]["num_stack"])
        self.learning_rate = a.lr if a.lr else cfg["algorithm"]["learning_rate"]
        self.model = ActorCritic(cfg).to(self.device)
        self.motion_sampler = self.env.motion_sampler
        self.amp_normalizer = Normalizer(cfg["env"]["num_amp_obs"], self.device)
        self.discriminator = Discriminator(cfg["env"]["num_amp_obs"] * 2).to(self.device)
        self.amp_storage = ReplayBuffer(cfg["env"]["num_amp_obs"], cfg["motion"]["replay_buffer_size"], self.device)
        self.optimizer = torch.optim.Adam([{"name": "actor_critic", "params": self.model.parameters(), "lr": self.learning_rate}])
        self.discriminator_optimizer = torch.optim.RMSprop([
            {"name": "amp_trunk", "params": self.discriminator.trunk.parameters(), "weight_decay": 1e-2, "lr": cfg["algorithm"]["discriminator_lr"]},
            {"name": "amp_head", "params": self.discriminator.amp_linear.parameters(), "weight_decay": 5e-1, "lr": cfg["algorithm"]["discriminator_lr"]},
        ])
        self.out = ROOT / "out" / "train" / a.name
        self.out.mkdir(parents=True, exist_ok=True)
        self.start_it = 0
        self._load()
        H, N = cfg["runner"]["horizon_length"], self.env.num_envs
        # 決まった相手（--opp）：初めの opp_frac の場面では、赤のロボットを止めた重みで動かし、その分は学習に使わない（learn が偽）。
        # 自己対戦だけでは、相手も同じように譲るので、ボールを取り合う力を学べない（s1k は p1a に 0.17 対 0.99 で負けた）
        self.learn = torch.ones(N, dtype=torch.bool, device=self.device)
        self.opp = None
        if getattr(a, "opp", None):
            self.opp = copy.deepcopy(self.model)
            d = torch.load(ROOT / a.opp, map_location=self.device, weights_only=False)
            self.opp.load_state_dict(widen(d["model"], self.opp.state_dict(), cfg["env"]["num_observations"], cfg["runner"]["num_stack"]), strict=False)
            self.opp.eval()
            n_w = int(round(self.env.W * a.opp_frac))
            self.learn = ~((self.env.wid < n_w) & (self.env.team < 0))
            print(f"決まった相手：{a.opp}（{n_w} 場面の赤）", flush=True)
        self.buffer = ExperienceBuffer(H, N, self.device)
        for k, shp, dt in [("actions", (self.env.num_actions,), None), ("obses", (self.env.num_obs,), None),
                           ("critic_obses", (self.env.num_critic_obs,), None), ("privileged_obses", (self.env.num_privileged_obs,), None),
                           ("stacked_obses", (self.env.num_stack, self.env.num_obs), None), ("mirrored_obses", (self.env.num_obs,), None),
                           ("mirrored_stacked_obses", (self.env.num_stack, self.env.num_obs), None), ("rewards", (2,), None),
                           ("dones", (), bool), ("time_outs", (), bool)]:
            self.buffer.add_buffer(k, shp, dtype=dt)

    # ---------- 区切りの保存と読み込み ----------
    def _ckpts(self):
        return sorted(glob.glob(str(self.out / "model_*.pth")), key=lambda p: int(Path(p).stem.split("_")[1]))

    def _load(self):
        ck = self._ckpts()
        if ck and not self.a.play:                          # 続き（止まった時のやり直し）
            d = torch.load(ck[-1], map_location=self.device, weights_only=False)
            self.model.load_state_dict(d["model"])
            self.discriminator.load_state_dict(d["discriminator"])
            if "optimizer" in d:
                self.optimizer.load_state_dict(d["optimizer"])
                self.discriminator_optimizer.load_state_dict(d["discriminator_optimizer"])
                self.amp_normalizer.mean, self.amp_normalizer.var, self.amp_normalizer.count = d["amp_norm"]
                self.learning_rate = d["lr"]
                self.start_it = d["it"]
            print(f"続きから：{ck[-1]}（{self.start_it} 回目から）", flush=True)
            return
        path = self.a.init if not self.a.play else (self.a.init or (ck[-1] if ck else None))
        if path:
            d = torch.load(ROOT / path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(widen(d["model"], self.model.state_dict(), self.cfg["env"]["num_observations"],
                                             self.cfg["runner"]["num_stack"]), strict=False)
            if "discriminator" in d:
                self.discriminator.load_state_dict(d["discriminator"], strict=False)
            print(f"初めの重み：{path}", flush=True)

    def _save(self, it):
        d = {"model": self.model.state_dict(), "discriminator": self.discriminator.state_dict(),
             "optimizer": self.optimizer.state_dict(), "discriminator_optimizer": self.discriminator_optimizer.state_dict(),
             "amp_norm": (self.amp_normalizer.mean, self.amp_normalizer.var, self.amp_normalizer.count),
             "lr": self.learning_rate, "it": it, "cfg": self.a.cfg}
        tmp = self.out / f"model_{it}.pth.tmp"
        torch.save(d, tmp)
        os.replace(tmp, self.out / f"model_{it}.pth")

    # ---------- 方策だけを動かして数える ----------
    def play(self, steps):
        obs, infos = self.env.reset()
        stacked = infos["stacked_obs"]
        ep_goal, ep_fall, n_ep = 0, 0, 0
        t0 = time.time()
        for _ in range(steps):
            with torch.no_grad():
                act = self.model(obs, stacked)
            obs, rew, done, infos = self.env.step(act)
            stacked = infos["stacked_obs"]
            ep_goal += int(infos["success"].sum())
            ep_fall += int((infos["fall"] > 0).sum())
            n_ep += int(done.sum())
        res = dict(episodes=n_ep, goals=ep_goal, falls=ep_fall, steps=steps, envs=self.env.num_envs,
                   sim_seconds=round(steps * self.env.dt, 1), wall=round(time.time() - t0, 1))
        print(res, flush=True)
        return res

    # ---------- 学習（upstream/code/utils/runner.py の train と同じ計算） ----------
    def train(self):
        cfg, al = self.cfg, self.cfg["algorithm"]
        H = cfg["runner"]["horizon_length"]
        obs, infos = self.env.reset()
        critic_obs, privileged_obs, stacked_obs, amp_obs = infos["critic_obs"], infos["privileged_obs"], infos["stacked_obs"], infos["amp_obs"]
        logf = open(self.out / "log.csv", "a", newline="")
        log = csv.writer(logf)
        if self.start_it == 0:
            log.writerow(["it", "time", "reward", "success", "fall", "episodes", "value_loss", "actor_loss", "amp_loss", "kl", "lr", "sec_per_it",
                          "area", "bump"])
        termf = open(self.out / "terms.csv", "a", newline="")
        terms = csv.writer(termf)
        if self.start_it == 0:
            terms.writerow(["it"] + list(self.env.reward_names))
        last_save = time.time()
        ep_sum = {"reward": 0.0, "success": 0.0, "fall": 0.0, "episodes": 0}
        cur_rew = torch.zeros(self.env.num_envs, device=self.device)
        for it in range(self.start_it, self.a.iters):
            t_it = time.time()
            st_sum = {"area": 0.0, "bump": 0.0}
            term_sum = {k: 0.0 for k in self.env.reward_names}
            for n in range(H):
                self.buffer.update_data("obses", n, obs)
                self.buffer.update_data("critic_obses", n, critic_obs)
                self.buffer.update_data("privileged_obses", n, privileged_obs)
                self.buffer.update_data("stacked_obses", n, stacked_obs)
                self.buffer.update_data("mirrored_obses", n, self.env.mirror_obs(obs))
                self.buffer.update_data("mirrored_stacked_obses", n, self.env.mirror_obs(stacked_obs))
                with torch.no_grad():
                    dist, _ = self.model.act(obs, stacked_obs)
                    act = dist.sample()
                    if self.opp is not None:
                        act = torch.where(self.learn.unsqueeze(-1), act, self.opp(obs, stacked_obs))
                obs, rew, done, infos = self.env.step(act)
                critic_obs, privileged_obs, stacked_obs = infos["critic_obs"], infos["privileged_obs"], infos["stacked_obs"]
                last_amp_obs = infos["last_amp_obs"]
                self.amp_storage.insert(amp_obs[self.learn], last_amp_obs[self.learn])
                with torch.no_grad():
                    a0 = self.amp_normalizer.normalize(amp_obs)
                    a1 = self.amp_normalizer.normalize(last_amp_obs)
                    amp_rew = 1 + torch.tanh(0.4 * self.discriminator(torch.cat([a0, a1], dim=-1)).squeeze(-1))
                    reward = rew.clone()
                    reward[:, 1] += al["amp_reward_coef"] * amp_rew
                amp_obs = infos["amp_obs"]
                self.buffer.update_data("actions", n, act)
                self.buffer.update_data("rewards", n, reward)
                cont = infos.get("continued", torch.zeros_like(done))   # 倒れて起き上がっただけ（区切りにしない）
                self.buffer.update_data("dones", n, done & ~cont)
                self.buffer.update_data("time_outs", n, infos["time_outs"] & ~cont)
                cur_rew += reward.sum(-1)
                for k_ in st_sum:
                    st_sum[k_] += float(infos["stats"][k_])
                for k_, v_ in infos["rew_terms"].items():
                    term_sum[k_] += float(v_.mean())
                dl = done & self.learn                         # 数えるのは学ぶロボットだけ
                if dl.any():
                    ep_sum["reward"] += float(cur_rew[dl].sum())
                    ep_sum["success"] += float(infos["success"][dl].sum())
                    ep_sum["fall"] += float(infos["fall"][dl].sum())
                    ep_sum["episodes"] += int(dl.sum())
                cur_rew[done] = 0.0

            with torch.no_grad():
                old_dist, _ = self.model.act(self.buffer["obses"], self.buffer["stacked_obses"])
                old_actions_log_prob = old_dist.log_prob(self.buffer["actions"]).sum(dim=-1)
                values = self.model.est_values(self.buffer["critic_obses"])
                last_values = self.model.est_values(critic_obs)
                self.buffer["rewards"][self.buffer["time_outs"]] += al["gamma"] * values[self.buffer["time_outs"]]
                advantages = discount_values(self.buffer["rewards"], self.buffer["dones"] | self.buffer["time_outs"], values, last_values,
                                             al["gamma"], al["lam"])
                returns = values + advantages
                al_ = advantages[:, self.learn]
                advantages = (advantages - al_.mean(dim=(0, 1))) / (al_.std(dim=(0, 1)) + 1e-8)

            stats = {}
            nmb = al["num_mini_batches"]
            lidx = self.learn.repeat(H).nonzero().flatten()      # (H, N) を並べた中の、学ぶロボットの番号
            mbs = len(lidx) // nmb
            indices = lidx[torch.randperm(len(lidx), device=self.device)[:mbs * nmb]]
            amp_policy = self.amp_storage.feed_forward_generator(al["num_learning_epochs"] * nmb, mbs)
            amp_expert = self.motion_sampler.feed_forward_generator(al["num_learning_epochs"] * nmb, mbs)
            adv_coef = torch.tensor(al["advantage_coef"], device=self.device)
            for _ in range(al["num_learning_epochs"]):
                for i in range(nmb):
                    bi = indices[i * mbs:(i + 1) * mbs]
                    dist, privileged_obs_est = self.model.act(self.buffer["obses"].flatten(0, 1)[bi], self.buffer["stacked_obses"].flatten(0, 1)[bi])
                    values = self.model.est_values(self.buffer["critic_obses"].flatten(0, 1)[bi])
                    value_loss = F.mse_loss(values, returns.flatten(0, 1)[bi])
                    actions_log_prob = dist.log_prob(self.buffer["actions"].flatten(0, 1)[bi]).sum(dim=-1)
                    actor_loss = surrogate_loss(old_actions_log_prob.flatten(0, 1)[bi], actions_log_prob,
                                                (advantages.flatten(0, 1)[bi] * adv_coef).sum(dim=-1))
                    policy_state, policy_next_state = next(amp_policy)
                    expert_state, expert_next_state = next(amp_expert)
                    with torch.no_grad():
                        policy_state = self.amp_normalizer.normalize(policy_state)
                        policy_next_state = self.amp_normalizer.normalize(policy_next_state)
                        expert_state = self.amp_normalizer.normalize(expert_state)
                        expert_next_state = self.amp_normalizer.normalize(expert_next_state)
                    policy_d = self.discriminator(torch.cat([policy_state, policy_next_state], dim=-1))
                    expert_d = self.discriminator(torch.cat([expert_state, expert_next_state], dim=-1))
                    amp_loss = -torch.tanh(0.4 * expert_d).mean() + torch.tanh(0.4 * policy_d).mean()
                    expert_data = torch.cat([expert_state, expert_next_state], dim=-1)
                    policy_data = torch.cat([policy_state, policy_next_state], dim=-1)
                    alpha = torch.rand(expert_data.size(0), 1, device=self.device)
                    interpolates = (alpha * expert_data + (1 - alpha) * policy_data).requires_grad_(True)
                    interpolates_d = self.discriminator(interpolates)
                    grad = torch.autograd.grad(outputs=interpolates_d, inputs=interpolates, grad_outputs=torch.ones_like(interpolates_d),
                                               create_graph=True, retain_graph=True, only_inputs=True)[0]
                    grad_pen_loss = 10 * ((torch.sqrt(torch.sum(grad.view(grad.size(0), -1) ** 2, dim=1) + 1e-12) - 1) ** 2).mean()
                    clip = cfg["normalization"]["clip_actions"]
                    bound_loss = torch.clip(dist.loc - clip, min=0.0).square().mean() + torch.clip(dist.loc + clip, max=0.0).square().mean()
                    entropy = dist.entropy().sum(dim=-1).mean()
                    reconstruction_loss = F.mse_loss(privileged_obs_est, self.buffer["privileged_obses"].flatten(0, 1)[bi])
                    mirrored_dist, _ = self.model.act(self.buffer["mirrored_obses"].flatten(0, 1)[bi],
                                                      self.buffer["mirrored_stacked_obses"].flatten(0, 1)[bi])
                    symmetric_loss = F.mse_loss(dist.loc, self.env.mirror_act(mirrored_dist.loc))
                    loss = (value_loss + actor_loss + al["bound_coef"] * bound_loss + al["entropy_coef"] * entropy
                            + al["reconstruction_coef"] * reconstruction_loss + al["amp_coef"] * amp_loss
                            + al["grad_pen_coef"] * grad_pen_loss + al["symmetric_coef"] * symmetric_loss)
                    self.optimizer.zero_grad()
                    self.discriminator_optimizer.zero_grad()
                    loss.backward()
                    if it < self.a.warmup:                  # 慣らし：方策は変えず、評価役と比べ役だけを学習する
                        for mod in (self.model.actor, self.model.encoder, self.model.decoder):
                            for p_ in mod.parameters():
                                p_.grad = None
                        self.model.logstd.grad = None
                    torch.nn.utils.clip_grad_norm_([p_ for p_ in self.model.parameters() if p_.grad is not None], 1.0)
                    self.optimizer.step()
                    self.discriminator_optimizer.step()
                    for k, v in (("value_loss", value_loss), ("actor_loss", actor_loss), ("amp_loss", amp_loss)):
                        stats[k] = stats.get(k, 0.0) + v.item()
                    self.amp_normalizer.update(policy_state)
                    self.amp_normalizer.update(expert_state)
                    with torch.no_grad():
                        kl = torch.sum(torch.log(dist.scale / old_dist.scale.flatten(0, 1)[bi])
                                       + 0.5 * (torch.square(old_dist.scale.flatten(0, 1)[bi]) + torch.square(dist.loc - old_dist.loc.flatten(0, 1)[bi]))
                                       / torch.square(dist.scale) - 0.5, axis=-1).mean()
                        if it < self.a.warmup:
                            pass
                        elif kl > al["desired_kl"] * 2:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl < al["desired_kl"] / 2:
                            self.learning_rate = min(self.a.max_lr, self.learning_rate * 1.5)
                        for pg in self.optimizer.param_groups:
                            pg["lr"] = self.learning_rate
                        stats["kl"] = stats.get("kl", 0.0) + kl.item()
            k = al["num_learning_epochs"] * nmb
            ne = max(ep_sum["episodes"], 1)
            log.writerow([it + 1, time.strftime("%m-%d %H:%M:%S"), round(ep_sum["reward"] / ne, 2), round(ep_sum["success"] / ne, 3),
                          round(ep_sum["fall"] / ne, 3), ep_sum["episodes"], round(stats["value_loss"] / k, 4), round(stats["actor_loss"] / k, 4),
                          round(stats["amp_loss"] / k, 4), round(stats["kl"] / k, 4), f"{self.learning_rate:.2e}", round(time.time() - t_it, 2),
                          round(st_sum["area"] / H, 4), round(st_sum["bump"] / H, 4)])
            logf.flush()
            terms.writerow([it + 1] + [round(term_sum[k_] / H, 5) for k_ in self.env.reward_names])   # 1 歩の平均（重みをかけた後）
            termf.flush()
            ep_sum = {"reward": 0.0, "success": 0.0, "fall": 0.0, "episodes": 0}
            if (it + 1) % self.a.save_every == 0 or time.time() - last_save > self.a.save_minutes * 60 or it + 1 == self.a.iters:
                self._save(it + 1)
                last_save = time.time()
            print(f"{it + 1}/{self.a.iters}  {time.time() - t_it:.1f} 秒", flush=True)
        logf.close()
        termf.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--cfg", default="configs/kick.yaml")
    ap.add_argument("--init", default=None, help="初めの重み（続きの区切りがない時だけ使う）")
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--envs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save_every", type=int, default=100)
    ap.add_argument("--save_minutes", type=float, default=30)
    ap.add_argument("--lr", type=float, default=None, help="初めの学習率（続きから学ぶ時は小さくする）")
    ap.add_argument("--max_lr", type=float, default=1e-2, help="学習率の上限（KL で上げる時）。s1y3c・s2b は 1e-5 から 1e-4 まで上がり、150〜300 回で試合の待つ間の倒れが増えた")
    ap.add_argument("--warmup", type=int, default=0, help="初めのこの回数は、方策を変えず評価役と比べ役だけを学習する")
    ap.add_argument("--opp", default=None, help="決まった相手の重み（赤の一部をこの重みで動かし、学習に使わない）")
    ap.add_argument("--opp_frac", type=float, default=0.5, help="決まった相手と戦う場面の割合")
    ap.add_argument("--play", type=int, default=0, help="学習せずに、この歩数だけ方策を動かして数える")
    a = ap.parse_args()
    r = Runner(a)
    if a.play:
        r.play(a.play)
    else:
        r.train()
