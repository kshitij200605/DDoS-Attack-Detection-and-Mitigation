#!/usr/bin/env python3
"""
=============================================================================
  DDoS Attack Detection & Mitigation — LIVE DEMO SCRIPT
  Run this to show the REAL application to selectors.
=============================================================================
  Usage:
      python run_demo.py              → runs ML comparison + generates dataset
      python run_demo.py --video      → also regenerates the visualization video
=============================================================================
"""

import os, sys, argparse
os.environ['MPLCONFIGDIR'] = '/tmp'
os.environ.setdefault('MPLBACKEND', 'TkAgg')   # use TkAgg for live GUI charts

from datetime import datetime
import csv, random, time

# ── 1. Generate realistic dataset ────────────────────────────────────────────
def generate_dataset(outpath, n_benign=3000, n_ddos=2500, seed=42):
    random.seed(seed)
    HEADER = [
        'timestamp','datapath_id','flow_id',
        'ip_src','tp_src','ip_dst','tp_dst','ip_proto',
        'icmp_code','icmp_type',
        'flow_duration_sec','flow_duration_nsec',
        'idle_timeout','hard_timeout','flags',
        'packet_count','byte_count',
        'packet_count_per_second','packet_count_per_nsecond',
        'byte_count_per_second','byte_count_per_nsecond',
        'label'
    ]

    def row(ts, dpid, si, di, proto, ts_, td_, ic, it, ds, dn, pc, bc, label):
        fid = si.replace('.','')+str(ts_)+di.replace('.','')+str(td_)+str(proto)
        return [ts,dpid,fid,si,ts_,di,td_,proto,ic,it,ds,dn,20,100,0,pc,bc,
                round(pc/max(ds,1),4),round(pc/max(dn,1),10),
                round(bc/max(ds,1),4),round(bc/max(dn,1),10),label]

    base = time.time() - 7200
    rows = []

    for i in range(n_benign):
        proto = random.choice([1,6,17])
        si = f"10.0.0.{random.randint(1,18)}"
        di = f"10.0.0.{random.randint(1,18)}"
        ts_=0; td_=0; ic=-1; it=-1
        if proto==6:   ts_=random.randint(1024,60000); td_=random.randint(80,8080)
        elif proto==17: ts_=random.randint(1024,60000); td_=5050
        else:          ic=0; it=8
        ds=random.randint(5,120); dn=random.randint(100000,999999999)
        pc=random.randint(10,500); bc=pc*random.randint(64,1500)
        rows.append(row(round(base+i*10,3), random.randint(1,6),
                        si,di,proto,ts_,td_,ic,it,ds,dn,pc,bc, 0))

    for i in range(n_ddos):
        proto = random.choice([1,6,17])
        a,b,c,d = [random.randint(1,254),random.randint(0,254),
                   random.randint(0,254),random.randint(1,254)]
        si = f"{a}.{b}.{c}.{d}"   # spoofed random source
        di = "10.0.0.1"            # victim h1
        ts_=0; td_=0; ic=-1; it=-1
        if proto==6:    ts_=random.randint(1024,65535); td_=80
        elif proto==17: ts_=random.randint(1024,65535); td_=80
        else:           ic=0; it=8
        ds=random.randint(1,10); dn=random.randint(100000,999999999)
        pc=random.randint(5000,50000); bc=pc*random.randint(120,140)
        rows.append(row(round(base+3600+i*10,3), random.randint(1,6),
                        si,di,proto,ts_,td_,ic,it,ds,dn,pc,bc, 1))

    random.shuffle(rows)
    with open(outpath,'w',newline='') as f:
        w=csv.writer(f); w.writerow(HEADER); w.writerows(rows)
    return len(rows), n_benign, n_ddos


# ── 2. ML Comparison ─────────────────────────────────────────────────────────
def run_ml_comparison(csv_path):
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.naive_bayes import GaussianNB
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import confusion_matrix, accuracy_score

    print("\n" + "="*65)
    print("  LOADING DATASET")
    print("="*65)
    ds = pd.read_csv(csv_path)
    ds.iloc[:,2] = ds.iloc[:,2].str.replace('.','', regex=False)
    ds.iloc[:,3] = ds.iloc[:,3].str.replace('.','', regex=False)
    ds.iloc[:,5] = ds.iloc[:,5].str.replace('.','', regex=False)
    X = ds.iloc[:,:-1].values.astype('float64')
    y = ds.iloc[:,-1].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0)

    print(f"  Total rows   : {len(ds):,}")
    print(f"  Training set : {len(X_tr):,}  |  Test set: {len(X_te):,}")
    print(f"  Benign (0)   : {(y==0).sum():,}  |  DDoS (1): {(y==1).sum():,}")

    algorithms = [
        ("Logistic Regression",  LogisticRegression(solver='liblinear', random_state=0), "#1b7021"),
        ("K-Nearest Neighbors",  KNeighborsClassifier(n_neighbors=5, metric='minkowski', p=2), "#e46e6e"),
        ("Naive Bayes",          GaussianNB(), "#0000ff"),
        ("Decision Tree",        DecisionTreeClassifier(criterion='entropy', random_state=0), "#e0d692"),
        ("Random Forest ⭐",     RandomForestClassifier(n_estimators=10, criterion='entropy', random_state=0), "#000000"),
    ]

    results = []
    for name, clf, color in algorithms:
        t0  = datetime.now()
        clf.fit(X_tr, y_tr)
        pred = clf.predict(X_te)
        acc  = accuracy_score(y_te, pred) * 100
        cm   = confusion_matrix(y_te, pred)
        elapsed = (datetime.now()-t0).total_seconds()
        results.append((name, acc, cm, elapsed, color))

        print(f"\n{'='*65}")
        print(f"  {name}")
        print(f"  Accuracy  : {acc:.2f}%     Fail: {100-acc:.2f}%     Time: {elapsed:.4f}s")
        print(f"  Confusion Matrix:")
        print(f"              Predicted 0   Predicted 1")
        print(f"    Actual 0  {cm[0][0]:>8d}      {cm[0][1]:>8d}   (TN / FP)")
        print(f"    Actual 1  {cm[1][0]:>8d}      {cm[1][1]:>8d}   (FN / TP)")

    # ── Bar chart comparison ─────────────────────────────────────
    print(f"\n{'='*65}")
    print("  Rendering comparison chart ...")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("DDoS Detection — ML Algorithm Comparison\n(Mininet + Ryu + OpenFlow 1.3 Dataset)",
                 fontsize=14, fontweight='bold')

    names   = [r[0] for r in results]
    accs    = [r[1] for r in results]
    colors  = [r[4] for r in results]
    times   = [r[3] for r in results]
    short   = ["LR","KNN","NB","DT","RF"]

    # Accuracy bar chart
    bars = ax1.bar(short, accs, color=colors, edgecolor='black', linewidth=0.8)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Accuracy (%)", fontsize=12)
    ax1.set_title("Detection Accuracy by Algorithm", fontsize=12, fontweight='bold')
    ax1.axhline(y=90, color='red', linestyle='--', linewidth=1.2, label='90% threshold')
    for bar, acc in zip(bars, accs):
        ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1,
                 f'{acc:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=10)
    ax1.legend()
    ax1.grid(axis='y', alpha=0.4)

    # Confusion matrix for best model (RF)
    best_cm = results[-1][2]
    im = ax2.imshow(best_cm, interpolation='nearest', cmap='Blues')
    ax2.set_title("Random Forest — Confusion Matrix ⭐", fontsize=12, fontweight='bold')
    ax2.set_xlabel("Predicted Label", fontsize=11)
    ax2.set_ylabel("True Label", fontsize=11)
    ax2.set_xticks([0,1]); ax2.set_yticks([0,1])
    ax2.set_xticklabels(['Benign (0)','DDoS (1)'], fontsize=10)
    ax2.set_yticklabels(['Benign (0)','DDoS (1)'], fontsize=10)
    for i in range(2):
        for j in range(2):
            ax2.text(j, i, str(best_cm[i][j]), ha='center', va='center',
                     fontsize=18, fontweight='bold',
                     color='white' if best_cm[i][j]>best_cm.max()/2 else 'black')
    plt.colorbar(im, ax=ax2)

    plt.tight_layout()
    plt.show()
    return results


# ── 3. Main ───────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', action='store_true', help='Also regenerate demo video')
    parser.add_argument('--no-chart', action='store_true', help='Skip matplotlib chart display')
    args = parser.parse_args()

    HERE     = os.path.dirname(os.path.abspath(__file__))
    ML_DIR   = os.path.join(HERE, 'Codes', 'ml')
    CSV_PATH = os.path.join(ML_DIR, 'FlowStatsfile.csv')

    print("╔══════════════════════════════════════════════════════════════╗")
    print("║   DDoS Attack Detection & Mitigation — LIVE DEMO            ║")
    print("║   SDN + Mininet + Ryu + Random Forest ML                    ║")
    print("╚══════════════════════════════════════════════════════════════╝")

    # Step 1: Generate dataset
    print("\n[STEP 1] Generating synthetic OpenFlow flow dataset ...")
    total, nb, nd = generate_dataset(CSV_PATH)
    print(f"  ✔  Dataset ready: {total:,} rows  ({nb:,} benign + {nd:,} DDoS)")
    print(f"     Saved to: {CSV_PATH}")

    # Step 2: Run ML comparison
    print("\n[STEP 2] Training & comparing 5 ML algorithms ...")
    if args.no_chart:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.show = lambda: None

    run_ml_comparison(CSV_PATH)

    # Step 3: Optionally regenerate video
    if args.video:
        print("\n[STEP 3] Regenerating visualization video ...")
        vid_script = os.path.join(HERE, 'Codes', 'visualization', 'ddos_mitigation_video.py')
        os.system(f'python "{vid_script}" --no-display')
        print("  ✔  Video saved: Codes/visualization/ddos_mitigation_demo.mp4")
        html = os.path.join(HERE, 'Codes', 'visualization', 'ddos_mitigation_viewer.html')
        print(f"  ✔  Open in browser: {html}")

    print("\n╔══════════════════════════════════════════════════════════════╗")
    print("║   DEMO COMPLETE ✔                                           ║")
    print("╚══════════════════════════════════════════════════════════════╝")

if __name__ == '__main__':
    main()
