#!/usr/bin/env python3
"""Generate and display an animated video of SDN DDoS detection & mitigation.

This script visualizes the exact workflow implemented across:
  - Codes/mininet/topology.py        (s1-s6 OpenFlow 1.3 switches, h1-h18 hosts)
  - Codes/controller/mitigation_module.py (OFPFlowStats polling + Random Forest)
  - Codes/controller/switchm.py      (ARP IP-to-port binding & block_port rule)

Outputs:
  - ddos_mitigation_demo.mp4   (1280x720 H.264 video)
  - ddos_mitigation_viewer.html (interactive HTML5 player with chapter jumps)
"""

import argparse
import os
import subprocess
import sys
import webbrowser
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import imageio.v2 as imageio
import matplotlib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class PhaseInfo:
    """Metadata describing one stage of the DDoS mitigation timeline."""

    name: str
    start_sec: float
    end_sec: float
    mitigation_flag: int
    status_text: str
    accent_color: str


PHASES = [
    PhaseInfo(
        name="Phase 1: Normal Baseline",
        start_sec=0.0,
        end_sec=5.0,
        mitigation_flag=0,
        status_text="Traffic is Legitimate! (ARP bindings learned)",
        accent_color="#22c55e",
    ),
    PhaseInfo(
        name="Phase 2: DDoS Flood Attack",
        start_sec=5.0,
        end_sec=10.0,
        mitigation_flag=0,
        status_text="h5 floods h1 (10.0.0.1) with spoofed IPs!",
        accent_color="#ef4444",
    ),
    PhaseInfo(
        name="Phase 3: ML Anomaly Detection",
        start_sec=10.0,
        end_sec=14.0,
        mitigation_flag=1,
        status_text="NOTICE!! DoS Attack Detected -> Victim: h1",
        accent_color="#f59e0b",
    ),
    PhaseInfo(
        name="Phase 4: OpenFlow Mitigation",
        start_sec=14.0,
        end_sec=20.0,
        mitigation_flag=1,
        status_text="block_port(s2, port=2) DROP installed; h1 safe!",
        accent_color="#38bdf8",
    ),
]

TOTAL_DURATION_SEC = 20.0
FPS = 15


def train_rf_detector():
    """Train a RandomForestClassifier on synthetic OpenFlow flow statistics.

    Mirrors the hyperparameters in Codes/controller/mitigation_module.py
    (n_estimators=10, criterion='entropy', random_state=0) over 20 numeric flow
    features so the detection accuracy and phase predictions are real ML outputs.
    """
    rng = np.random.default_rng(42)
    n_benign = 600
    n_ddos = 600

    benign_pps = rng.uniform(5.0, 40.0, n_benign)
    ddos_pps = rng.uniform(250.0, 1200.0, n_ddos)

    def make_features(pps, is_ddos):
        n = len(pps)
        duration_sec = rng.integers(1, 25, n) if not is_ddos else rng.integers(1, 5, n)
        pkt_count = pps * duration_sec
        avg_size = rng.uniform(64, 900, n) if not is_ddos else rng.uniform(120, 140, n)
        byte_count = pkt_count * avg_size
        bps = byte_count / np.maximum(duration_sec, 1)
        proto = rng.choice([1, 6, 17], n)
        return np.column_stack(
            [
                rng.uniform(1.7e9, 1.7e9 + 500, n),  # timestamp
                rng.integers(1, 7, n),               # datapath_id
                rng.integers(100000, 999999, n),     # flow_id
                rng.integers(1000001, 1000019, n)
                if not is_ddos
                else rng.integers(10000000, 99999999, n),  # spoofed src IP
                rng.integers(1024, 65535, n),        # tp_src
                np.full(n, 1000001),                 # ip_dst (10.0.0.1)
                np.full(n, 80),                      # tp_dst
                proto,                               # ip_proto
                np.full(n, -1),                      # icmp_code
                np.where(proto == 1, 8, -1),         # icmp_type
                duration_sec,                        # flow_duration_sec
                rng.integers(1000, 999999, n),       # flow_duration_nsec
                np.full(n, 20),                      # idle_timeout
                np.full(n, 100),                     # hard_timeout
                np.zeros(n),                         # flags
                pkt_count,                           # packet_count
                byte_count,                          # byte_count
                pps,                                 # packet_count_per_second
                pps / 1e9,                           # packet_count_per_nsecond
                bps,                                 # byte_count_per_second
                bps / 1e9,                           # byte_count_per_nsecond
            ]
        )

    X = np.vstack([make_features(benign_pps, False), make_features(ddos_pps, True)])
    y = np.concatenate([np.zeros(n_benign, dtype=int), np.ones(n_ddos, dtype=int)])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=0
    )
    clf = RandomForestClassifier(n_estimators=10, criterion="entropy", random_state=0)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred) * 100.0
    cm = confusion_matrix(y_test, y_pred)

    # Evaluate representative flow batches for normal vs attack windows
    normal_batch = np.vstack([make_features(rng.uniform(8, 35, 18), False), make_features(rng.uniform(280, 500, 1), True)])
    attack_batch = np.vstack([make_features(rng.uniform(8, 35, 4), False), make_features(rng.uniform(400, 1100, 24), True)])
    normal_legit_pct = (clf.predict(normal_batch) == 0).mean() * 100.0
    attack_legit_pct = (clf.predict(attack_batch) == 0).mean() * 100.0

    return {
        "accuracy": acc,
        "cm": cm,
        "normal_legit_pct": normal_legit_pct,
        "attack_legit_pct": attack_legit_pct,
    }


def traffic_curves(t_arr):
    """Compute smooth legitimate and DDoS traffic curves (packets/sec) for timeline."""
    legit = 24.0 + 4.0 * np.sin(1.7 * t_arr) + 2.0 * np.cos(3.1 * t_arr)
    # During peak congestion (t=6..14), legitimate throughput degrades slightly
    congestion = np.exp(-0.5 * ((t_arr - 10.5) / 2.2) ** 2) * 8.0
    legit = np.clip(legit - congestion, 10.0, 40.0)

    ddos = np.zeros_like(t_arr)
    # Ramp up at t=5.0, high plateau 6.0..14.0, steep drop when block_port activates at 14.0
    for i, t in enumerate(t_arr):
        if 5.0 <= t < 6.0:
            ddos[i] = 920.0 * (t - 5.0)
        elif 6.0 <= t < 14.0:
            ddos[i] = 920.0 + 55.0 * np.sin(5.0 * t)
        elif 14.0 <= t < 14.8:
            ddos[i] = 920.0 * max(0.0, 1.0 - (t - 14.0) / 0.8)
        else:
            ddos[i] = 0.0
    return legit, ddos


def get_phase(t):
    """Return the active PhaseInfo for timestamp t."""
    for phase in PHASES:
        if phase.start_sec <= t < phase.end_sec:
            return phase
    return PHASES[-1]


def build_topology_layout():
    """Return node coordinates for c0, switches s1..s6, and hosts."""
    switches = {
        f"s{i}": (1.2 + (i - 1) * 1.45, 4.4)
        for i in range(1, 7)
    }
    controller = {"c0": (4.82, 6.75)}
    hosts = {
        "h1": (0.55, 1.85),   # Victim web server (10.0.0.1)
        "h2": (1.20, 1.35),   # Benign client
        "h3": (1.85, 1.85),
        "h4": (2.25, 1.35),
        "h5": (2.65, 2.05),   # Attacker host
        "h6": (3.10, 1.35),
        "h7-h9": (4.10, 1.75),
        "h10-h12": (5.55, 1.75),
        "h13-h15": (7.00, 1.75),
        "h16-h18": (8.45, 1.75),
    }
    host_parent = {
        "h1": "s1",
        "h2": "s1",
        "h3": "s1",
        "h4": "s2",
        "h5": "s2",
        "h6": "s2",
        "h7-h9": "s3",
        "h10-h12": "s4",
        "h13-h15": "s5",
        "h16-h18": "s6",
    }
    return controller, switches, hosts, host_parent


def interpolate_path(points, progress):
    """Interpolate (x, y) along a polyline for progress in [0, 1]."""
    p = progress % 1.0
    segs = len(points) - 1
    scaled = p * segs
    idx = min(int(scaled), segs - 1)
    frac = scaled - idx
    x0, y0 = points[idx]
    x1, y1 = points[idx + 1]
    return x0 + (x1 - x0) * frac, y0 + (y1 - y0) * frac


def setup_figure_and_draw_frame(ml_stats):
    """Build reusable Matplotlib figure and return an update_frame(frame_idx) callback."""
    import matplotlib.gridspec as gridspec
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "sans-serif"]

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#0f172a")
    gs = gridspec.GridSpec(
        2, 2, width_ratios=[1.38, 1.0], height_ratios=[1.05, 1.0],
        left=0.03, right=0.98, top=0.845, bottom=0.05, wspace=0.14, hspace=0.28
    )

    ax_topo = fig.add_subplot(gs[:, 0])
    ax_chart = fig.add_subplot(gs[0, 1])
    ax_log = fig.add_subplot(gs[1, 1])

    controller, switches, hosts, host_parent = build_topology_layout()
    t_full = np.linspace(0.0, TOTAL_DURATION_SEC, int(TOTAL_DURATION_SEC * FPS) + 1)
    legit_full, ddos_full = traffic_curves(t_full)

    # Pre-create header banner text
    title_text = fig.text(
        0.03, 0.956,
        "SDN DDoS Attack Detection & Mitigation using Machine Learning (Mininet + Ryu + Random Forest)",
        color="#f8fafc", fontsize=13.2, fontweight="bold", va="center",
    )
    subtitle_text = fig.text(
        0.03, 0.916, "", color="#22c55e", fontsize=10.5, fontweight="bold", va="center"
    )
    time_badge = fig.text(
        0.98, 0.935, "", color="#cbd5e1", fontsize=10.5, fontweight="bold",
        ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#1e293b", edgecolor="#334155"),
    )

    # Paths for animated packets
    benign_path_1 = [hosts["h2"], switches["s1"], hosts["h1"]]
    benign_path_2 = [hosts["h7-h9"], switches["s3"], switches["s2"], switches["s1"], hosts["h1"]]
    attack_path = [hosts["h5"], switches["s2"], switches["s1"], hosts["h1"]]
    stats_path_1 = [switches["s2"], controller["c0"]]
    stats_path_2 = [switches["s1"], controller["c0"]]

    def draw_frame(frame_idx):
        t = min(frame_idx / FPS, TOTAL_DURATION_SEC)
        phase = get_phase(t)

        subtitle_text.set_text(f"{phase.name}  |  {phase.status_text}")
        subtitle_text.set_color(phase.accent_color)
        time_badge.set_text(f"t = {t:04.1f}s / {TOTAL_DURATION_SEC:.0f}s")

        # --- 1. Topology Panel ---
        ax_topo.clear()
        ax_topo.set_facecolor("#111827")
        ax_topo.set_xlim(0.0, 9.2)
        ax_topo.set_ylim(0.5, 7.6)
        ax_topo.set_xticks([])
        ax_topo.set_yticks([])
        for spine in ax_topo.spines.values():
            spine.set_edgecolor("#334155")
            spine.set_linewidth(1.2)
        ax_topo.set_title(
            "OpenFlow 1.3 SDN Topology (6 Switches, 18 Hosts)",
            color="#e2e8f0", fontsize=11, fontweight="bold", pad=8,
        )

        # Control-plane dashed links (c0 <-> s1..s6)
        cx, cy = controller["c0"]
        for s_name, (sx, sy) in switches.items():
            ctrl_active = 10.0 <= t < 15.0
            ax_topo.plot(
                [cx, sx], [cy, sy],
                linestyle="--",
                linewidth=1.4 if ctrl_active else 0.9,
                color="#f59e0b" if ctrl_active else "#334155",
                alpha=0.85 if ctrl_active else 0.55,
                zorder=1,
            )

        # Switch backbone links (s1-s2-s3-s4-s5-s6)
        for i in range(1, 6):
            x0, y0 = switches[f"s{i}"]
            x1, y1 = switches[f"s{i+1}"]
            under_flood = (i == 1) and (5.0 <= t < 14.0)
            ax_topo.plot(
                [x0, x1], [y0, y1],
                linewidth=4.0 if under_flood else 2.6,
                color="#ef4444" if under_flood else "#475569",
                zorder=2,
            )

        # Host-to-switch links
        for h_name, (hx, hy) in hosts.items():
            sx, sy = switches[host_parent[h_name]]
            is_attacker_link = h_name == "h5" and t >= 5.0
            is_blocked = h_name == "h5" and t >= 14.0
            color = "#64748b"
            lw = 1.8
            ls = "-"
            if is_blocked:
                color = "#ef4444"
                ls = ":"
                lw = 2.2
            elif is_attacker_link:
                color = "#ef4444"
                lw = 3.2
            elif h_name == "h1":
                color = "#ef4444" if (5.5 <= t < 14.0) else "#22c55e"
                lw = 2.5
            ax_topo.plot([hx, sx], [hy, sy], linestyle=ls, linewidth=lw, color=color, zorder=2)

        # Animated benign packets (always flowing smoothly except brief congestion slowdown)
        for k in range(3):
            px, py = interpolate_path(benign_path_1, t * 0.55 + k / 3.0)
            ax_topo.scatter([px], [py], s=55, color="#22c55e", edgecolors="#dcfce7", linewidths=0.8, zorder=5)
        for k in range(2):
            px, py = interpolate_path(benign_path_2, t * 0.35 + k / 2.0)
            ax_topo.scatter([px], [py], s=48, color="#22c55e", edgecolors="#dcfce7", linewidths=0.8, zorder=5)

        # Animated DDoS flood packets (5.0s..14.0s reach h1; >=14.0s dropped at s2!)
        if 5.0 <= t < 14.0:
            for k in range(10):
                px, py = interpolate_path(attack_path, t * 1.15 + k / 10.0)
                ax_topo.scatter([px], [py], s=62, color="#ef4444", edgecolors="#fee2e2", linewidths=0.7, zorder=6)
        elif t >= 14.0:
            # Show packets trying to leave h5 and getting dropped before reaching s2
            for k in range(3):
                frac = ((t * 1.1 + k / 3.0) % 1.0) * 0.45
                hx, hy = hosts["h5"]
                sx, sy = switches["s2"]
                px, py = hx + (sx - hx) * frac, hy + (sy - hy) * frac
                ax_topo.scatter([px], [py], s=45, marker="x", color="#ef4444", linewidths=2.0, zorder=6)

        # Animated OpenFlow stats / FlowMod control messages (10.0s..15.5s)
        if 10.0 <= t < 15.5:
            for path in (stats_path_1, stats_path_2):
                px, py = interpolate_path(path, t * 0.9)
                ax_topo.scatter([px], [py], s=65, marker="D", color="#f59e0b", edgecolors="#fef3c7", linewidths=0.8, zorder=6)

        # Draw Ryu Controller box
        ctrl_box = patches.FancyBboxPatch(
            (cx - 1.55, cy - 0.42), 3.1, 0.84,
            boxstyle="round,pad=0.12", facecolor="#1e293b",
            edgecolor=phase.accent_color, linewidth=2.2, zorder=4,
        )
        ax_topo.add_patch(ctrl_box)
        ax_topo.text(
            cx, cy + 0.11, "c0: Ryu / OpenFlow Controller",
            color="#f8fafc", fontsize=9.5, fontweight="bold", ha="center", va="center", zorder=5,
        )
        ax_topo.text(
            cx, cy - 0.18,
            f"RandomForest ML  |  self.mitigation = {phase.mitigation_flag}",
            color=phase.accent_color, fontsize=8.2, fontweight="bold", ha="center", va="center", zorder=5,
        )

        # Draw Switches s1..s6
        for s_name, (sx, sy) in switches.items():
            s_edge = "#ef4444" if (s_name == "s2" and t >= 14.0) else ("#f59e0b" if 10.0 <= t < 14.0 else "#38bdf8")
            sw_patch = patches.FancyBboxPatch(
                (sx - 0.34, sy - 0.28), 0.68, 0.56,
                boxstyle="round,pad=0.06", facecolor="#1e3a5f",
                edgecolor=s_edge, linewidth=2.0, zorder=4,
            )
            ax_topo.add_patch(sw_patch)
            ax_topo.text(sx, sy, s_name, color="#f8fafc", fontsize=9.5, fontweight="bold", ha="center", va="center", zorder=5)

        # Draw Hosts
        for h_name, (hx, hy) in hosts.items():
            fc = "#1e293b"
            ec = "#64748b"
            label_extra = ""
            if h_name == "h1":
                if 5.5 <= t < 14.0:
                    fc, ec = "#7f1d1d", "#ef4444"
                    label_extra = "\nVICTIM"
                else:
                    fc, ec = "#14532d", "#22c55e"
                    label_extra = "\n10.0.0.1"
            elif h_name == "h5":
                if t >= 14.0:
                    fc, ec = "#450a0a", "#ef4444"
                    label_extra = "\nBLOCKED"
                elif t >= 5.0:
                    fc, ec = "#7f1d1d", "#ef4444"
                    label_extra = "\nATTACKER"
                else:
                    fc, ec = "#1e293b", "#94a3b8"
            elif h_name == "h2":
                fc, ec = "#14532d", "#22c55e"

            w = 0.78 if "-" in h_name else 0.56
            h_patch = patches.FancyBboxPatch(
                (hx - w / 2, hy - 0.25), w, 0.50,
                boxstyle="round,pad=0.05", facecolor=fc, edgecolor=ec, linewidth=1.6, zorder=4,
            )
            ax_topo.add_patch(h_patch)
            ax_topo.text(
                hx, hy, f"{h_name}{label_extra}",
                color="#f8fafc", fontsize=7.6 if "-" in h_name else 7.8,
                fontweight="bold", ha="center", va="center", zorder=5,
            )

        # Blocked port callout badge on s2 ingress port
        if t >= 14.0:
            bx = (hosts["h5"][0] + switches["s2"][0]) * 0.5
            by = (hosts["h5"][1] + switches["s2"][1]) * 0.5 + 0.1
            ax_topo.text(
                bx, by, "PORT BLOCKED\nprio=100 DROP\nhard_timeout=120s",
                color="#fef2f2", fontsize=7.5, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#991b1b", edgecolor="#ef4444", linewidth=1.5),
                zorder=7,
            )

        # Legend row at bottom of topology
        ax_topo.text(0.25, 0.72, "● Legitimate Traffic", color="#22c55e", fontsize=8.3, fontweight="bold", va="center")
        ax_topo.text(2.65, 0.72, "● DDoS Flood (--rand-source)", color="#ef4444", fontsize=8.3, fontweight="bold", va="center")
        ax_topo.text(5.75, 0.72, "◆ OpenFlow Stats / FlowMod", color="#f59e0b", fontsize=8.3, fontweight="bold", va="center")

        # --- 2. Traffic Rate Chart ---
        ax_chart.clear()
        ax_chart.set_facecolor("#111827")
        for spine in ax_chart.spines.values():
            spine.set_edgecolor("#334155")

        mask = t_full <= t + 1e-6
        ax_chart.axvspan(5.0, 10.0, color="#ef4444", alpha=0.10)
        ax_chart.axvspan(10.0, 14.0, color="#f59e0b", alpha=0.10)
        ax_chart.axvspan(14.0, 20.0, color="#38bdf8", alpha=0.08)

        ax_chart.plot(t_full[mask], ddos_full[mask], color="#ef4444", linewidth=2.4, label="Attack Traffic (pkts/s)")
        ax_chart.fill_between(t_full[mask], 0, ddos_full[mask], color="#ef4444", alpha=0.20)
        ax_chart.plot(t_full[mask], legit_full[mask], color="#22c55e", linewidth=2.2, label="Legitimate Traffic (pkts/s)")
        ax_chart.axvline(t, color="#e2e8f0", linestyle=":", linewidth=1.2)

        if t >= 10.0:
            ax_chart.axvline(10.0, color="#f59e0b", linestyle="--", linewidth=1.3)
            ax_chart.text(10.15, 920, "ML Detect", color="#fbbf24", fontsize=8.0, fontweight="bold")
        if t >= 14.0:
            ax_chart.axvline(14.0, color="#38bdf8", linestyle="--", linewidth=1.3)
            ax_chart.text(14.15, 920, "Mitigate", color="#38bdf8", fontsize=8.0, fontweight="bold")

        ax_chart.set_xlim(0.0, TOTAL_DURATION_SEC)
        ax_chart.set_ylim(0.0, 1080.0)
        ax_chart.set_title("Network Throughput at Victim h1 (10.0.0.1)", color="#e2e8f0", fontsize=10.5, fontweight="bold", pad=6)
        ax_chart.set_xlabel("Simulation Time (s)", color="#94a3b8", fontsize=8.8)
        ax_chart.set_ylabel("Packets / sec", color="#94a3b8", fontsize=8.8)
        ax_chart.tick_params(colors="#94a3b8", labelsize=8.2)
        ax_chart.grid(True, color="#1e293b", linewidth=0.8)
        ax_chart.legend(loc="upper left", fontsize=8.0, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0")

        # --- 3. ML & Controller Log Panel ---
        ax_log.clear()
        ax_log.set_facecolor("#111827")
        ax_log.set_xlim(0, 1)
        ax_log.set_ylim(0, 1)
        ax_log.set_xticks([])
        ax_log.set_yticks([])
        for spine in ax_log.spines.values():
            spine.set_edgecolor("#334155")
        ax_log.set_title("Random Forest Classifier & Ryu Controller Log", color="#e2e8f0", fontsize=10.5, fontweight="bold", pad=6)

        legit_pct = ml_stats["normal_legit_pct"] if t < 5.5 else (ml_stats["attack_legit_pct"] if t < 14.5 else ml_stats["normal_legit_pct"])
        verdict = "LEGITIMATE (>80%)" if legit_pct > 80.0 else "DDoS ATTACK (<=80%)"
        verdict_col = "#22c55e" if legit_pct > 80.0 else "#ef4444"

        cm = ml_stats["cm"]
        header_box = (
            f"RF Model (n_estimators=10, entropy)  |  Test Acc: {ml_stats['accuracy']:.2f}%\n"
            f"Confusion Matrix: [[{cm[0][0]}, {cm[0][1]}], [{cm[1][0]}, {cm[1][1]}]]  |  Legitimate Flows: {legit_pct:.1f}%"
        )
        ax_log.text(
            0.03, 0.87, header_box,
            color="#cbd5e1", fontsize=8.3, family="monospace", va="top",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#1e293b", edgecolor="#334155"),
        )
        ax_log.text(
            0.03, 0.62, f"Classifier Verdict: {verdict}   |   mitigation={phase.mitigation_flag}",
            color=verdict_col, fontsize=9.0, fontweight="bold", family="monospace", va="top",
        )

        logs = [
            (0.0, "[00.0s] Ryu controller started; RandomForest trained."),
            (1.5, "[01.5s] ARP learned: [s1][1]='10.0.0.1', [s2][2]='10.0.0.5'"),
            (5.0, "[05.0s] h5 -> h1 hping3 --rand-source --flood (ICMP/SYN/UDP)"),
            (10.0, "[10.0s] _monitor() -> OFPFlowStatsRequest sent to s1..s6"),
            (11.2, "[11.2s] NOTICE!! DoS Attack in Progress!!! Victim: h1"),
            (12.5, "[12.5s] self.mitigation = 1 (spoofed srcip check active)"),
            (14.0, "[14.0s] srcip not in arp_ip_to_port -> block_port(s2, 2)"),
            (15.5, "[15.5s] OFPFlowMod prio=100 DROP; benign traffic restored."),
        ]
        visible_logs = [msg for ts, msg in logs if t >= ts][-5:]
        log_block = "\n".join(visible_logs)
        ax_log.text(
            0.03, 0.48, log_block,
            color="#94a3b8", fontsize=7.6, family="monospace", va="top", linespacing=1.42,
        )

    return fig, draw_frame


def render_mp4(output_mp4: Path, ml_stats):
    """Render all frames with Matplotlib Agg and encode an H.264 MP4 video."""
    matplotlib.use("Agg", force=True)
    fig, draw_frame = setup_figure_and_draw_frame(ml_stats)
    total_frames = int(TOTAL_DURATION_SEC * FPS)

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(str(output_mp4), fps=FPS, codec="libx264", quality=8) as writer:
        for idx in range(total_frames + 1):
            draw_frame(idx)
            fig.canvas.draw()
            rgba = np.asarray(fig.canvas.buffer_rgba())
            writer.append_data(rgba[:, :, :3])

    import matplotlib.pyplot as plt
    plt.close(fig)
    return output_mp4


def write_html_viewer(output_html: Path, video_filename: str):
    """Write a standalone dark-themed HTML5 video viewer with phase chapter buttons."""
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>DDoS Attack Detection &amp; Mitigation Video</title>
  <style>
    body {{
      margin: 0; font-family: system-ui, -apple-system, sans-serif;
      background: #0f172a; color: #f8fafc;
      display: flex; flex-direction: column; align-items: center; padding: 24px;
    }}
    .card {{
      max-width: 1120px; width: 100%; background: #1e293b;
      border: 1px solid #334155; border-radius: 12px; padding: 20px;
      box-shadow: 0 12px 32px rgba(0,0,0,0.4);
    }}
    h1 {{ margin: 0 0 8px; font-size: 1.35rem; }}
    p {{ margin: 0 0 16px; color: #cbd5e1; font-size: 0.95rem; }}
    video {{ width: 100%; border-radius: 8px; background: #000; border: 1px solid #475569; }}
    .chapters {{ display: flex; flex-wrap: wrap; gap: 10px; margin-top: 14px; }}
    button {{
      background: #0f172a; color: #e2e8f0; border: 1px solid #475569;
      border-radius: 8px; padding: 8px 14px; cursor: pointer; font-weight: 600;
    }}
    button:hover {{ border-color: #38bdf8; color: #38bdf8; }}
  </style>
</head>
<body>
  <div class="card">
    <h1>SDN DDoS Attack Detection &amp; Mitigation — Working Demo</h1>
    <p>Mininet Topology (s1–s6, h1–h18) + Ryu OpenFlow 1.3 Controller + Random Forest Classifier + Port-Blocking Mitigation</p>
    <video id="demoVideo" controls autoplay loop>
      <source src="{video_filename}" type="video/mp4" />
      Your browser does not support HTML5 MP4 video playback.
    </video>
    <div class="chapters">
      <button onclick="jump(0)">00s: Normal Baseline</button>
      <button onclick="jump(5)">05s: DDoS Flood Attack</button>
      <button onclick="jump(10)">10s: ML Detection (Random Forest)</button>
      <button onclick="jump(14)">14s: OpenFlow Port Block Mitigation</button>
    </div>
  </div>
  <script>
    function jump(sec) {{
      const v = document.getElementById('demoVideo');
      v.currentTime = sec;
      v.play();
    }}
  </script>
</body>
</html>
"""
    output_html.write_text(html, encoding="utf-8")
    return output_html


def display_video(video_path: Path, html_path: Path, live_window: bool, ml_stats):
    """Display the mitigation video using live Matplotlib window or browser/system player."""
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    if live_window:
        if not has_display:
            print("No X11/Wayland DISPLAY found; cannot open live GUI window.")
            return
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation

        fig, draw_frame = setup_figure_and_draw_frame(ml_stats)
        total_frames = int(TOTAL_DURATION_SEC * FPS)
        _anim = FuncAnimation(fig, draw_frame, frames=total_frames + 1, interval=1000 / FPS, repeat=True)
        plt.show()
        return

    if not has_display:
        print(f"Video saved to {video_path} (viewer: {html_path}). No DISPLAY set for auto-launch.")
        return

    # Prefer opening the HTML5 player in browser/xdg-open so controls & chapters work cleanly
    try:
        subprocess.Popen(
            ["xdg-open", str(html_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except FileNotFoundError:
        webbrowser.open(html_path.resolve().as_uri())


def parse_args():
    parser = argparse.ArgumentParser(
        description="Render and display a video showing SDN DDoS detection & mitigation."
    )
    default_dir = Path(__file__).resolve().parent
    parser.add_argument(
        "--output",
        type=Path,
        default=default_dir / "ddos_mitigation_demo.mp4",
        help="Path for the rendered MP4 video.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Display interactive Matplotlib animation window instead of opening HTML viewer.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Only generate the MP4 and HTML viewer without launching a display window.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    print("Training RandomForestClassifier on OpenFlow flow-stat features...")
    ml_stats = train_rf_detector()
    print(f"Random Forest Test Accuracy: {ml_stats['accuracy']:.2f}%")

    print(f"Rendering DDoS mitigation video to {args.output} ...")
    video_path = render_mp4(args.output, ml_stats)
    html_path = write_html_viewer(video_path.with_name("ddos_mitigation_viewer.html"), video_path.name)
    print(f"Saved MP4 video: {video_path}")
    print(f"Saved HTML viewer: {html_path}")

    if not args.no_display:
        display_video(video_path, html_path, args.live, ml_stats)


if __name__ == "__main__":
    main()
