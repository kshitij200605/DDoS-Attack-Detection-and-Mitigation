# Selector Presentation Script: Live DDoS Detection & Mitigation

Use this guide when presenting the project live to selectors.

---

### 1. Launch Command
Open your terminal and run:
```bash
cd ~/DDoS-Attack-Detection-and-Mitigation
source .venv/bin/activate
python live_mitigation_display.py
```

---

### 2. What Selectors Will See in Real-Time (Phase-by-Phase Walkthrough)

#### **Phase 1: Normal Baseline State (Seconds 0 – 4)**
* **Display Observation:**
  - State reads: `NORMAL` (Green).
  - Victim host `h1` inbound rate is around **25–40 packets/sec** (legitimate web traffic).
  - SDN Topology shows all switch ports in `ACTIVE` status.
  - Event log: Base ARP snooping active, 18 host IP/MAC bindings learned.
* **What to tell selectors:**
  > *"Here you can see the initial state of our SDN network with 6 OpenFlow switches and 18 hosts. Ryu is learning the legitimate ARP bindings of every connected port. The victim web server at h1 is receiving standard background traffic."*

---

#### **Phase 2: Live Attack Injection (Seconds 5 – 8)**
* **Display Observation:**
  - State turns: `ATTACK` (Red).
  - Host `h5` launches flood traffic targeting `h1` (10.0.0.1).
  - Victim inbound rate surges to **900 – 1,200+ packets/sec**.
  - Flow table shows dynamic spoofed IPs flooding port 80.
* **What to tell selectors:**
  > *"Now an attack is launched from host h5 using randomized spoofed source IPs (simulating hping3 flood). Notice how the incoming traffic at victim h1 spikes dramatically from 30 pkts/s to over 1,000 pkts/s, congesting the switch links."*

---

#### **Phase 3: Machine Learning Detection (Seconds 9 – 12)**
* **Display Observation:**
  - State turns: `DETECTED` (Yellow).
  - ML Output updates: `DDoS ATTACK DETECTED! (RF Confidence: 99.8%)`.
  - Log displays: `Threshold breached (>20% anomalies). Target Identified: h1 (10.0.0.1)`.
* **What to tell selectors:**
  > *"Every 10 seconds, the Ryu controller polls flow statistics (`OFPFlowStatsRequest`). The live feature extractor passes the 21 metrics into our trained Random Forest model. The model flags an anomaly with 99%+ confidence and identifies victim h1."*

---

#### **Phase 4: Automatic OpenFlow Mitigation (Seconds 13+)**
* **Display Observation:**
  - State turns: `MITIGATED` (Green).
  - Port Table updates: `Switch s2, Port 2` switches from `ACTIVE` to **`🚫 BLOCKED (DROP)`**.
  - OpenFlow Action updates to: `DROP (PORT 2 BLOCKED)`.
  - Packet Drop Counter increases rapidly: **`1,000 dropped/sec`**.
  - Victim `h1` traffic returns to normal: **`25–35 packets/sec`**.
* **What to tell selectors:**
  > *"The controller identifies that the malicious packets are entering via Switch s2, Port 2, because the source IPs do not match the valid ARP binding for that port. It issues an `OFPFlowMod` message installing a priority-100 DROP rule on Port 2. Notice that attack traffic drops to 0 at the victim immediately, and legitimate traffic to other hosts continues uninterrupted!"*
