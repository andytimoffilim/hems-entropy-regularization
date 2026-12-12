import os
import glob
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr, ttest_rel, wilcoxon

warnings.filterwarnings("ignore")

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("Set2")
plt.rcParams["font.size"] = 12
plt.rcParams["axes.labelsize"] = 13
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["legend.fontsize"] = 11


class ResultVisualizer:
    """Statistical analyzer, LaTeX table generator, and visualizer for HEMS experiments."""

    def __init__(self, csv_path: str, out_dir: str = "./results/analysis"):
        self.df = pd.read_csv(csv_path)
        self.out_dir = out_dir
        os.makedirs(self.out_dir, exist_ok=True)

        if "arch" not in self.df.columns:
            self.df["arch"] = "resnet18"

        self.acc_col = "test_acc" if "test_acc" in self.df.columns else "val_acc"
        self.f1_col = "test_f1" if "test_f1" in self.df.columns else "val_f1"

        self.architectures = self.df["arch"].unique()
        self.datasets = self.df["dataset"].unique()

    def plot_scarcity_curves(
        self, dataset: str = "cifar10", arch: str = "resnet18", save: bool = True
    ) -> None:
        """Plot publication-ready Macro-F1 and Coverage R_hat across scarcity regimes."""
        df_sub = self.df[
            (self.df["arch"] == arch)
            & (self.df["dataset"] == dataset)
            & (self.df["regime"].str.contains("scarcity"))
        ].copy()

        if df_sub.empty:
            return

        df_sub["fraction"] = (
            df_sub["regime"].str.extract(r"(\d+\.?\d*)").astype(float) / 100.0
        )
        df_sub = df_sub.sort_values("fraction")

        arch_label = "ResNet-18" if arch == "resnet18" else "MobileNetV2"
        ds_label = dataset.upper().replace("CIFAR", "CIFAR-")

        frac_order = [0.05, 0.10, 0.30]
        x_pos = {f: i for i, f in enumerate(frac_order)}

        method_styles = {
            "baseline": {
                "label": "Baseline (CE)",
                "color": "#4C72B0",
                "marker": "o",
                "ls": "-",
            },
            "hems": {
                "label": "HEMS (Ours)",
                "color": "#DD8452",
                "marker": "s",
                "ls": "-",
            },
            "align_uniform": {
                "label": "Align+Uniform",
                "color": "#55A868",
                "marker": "^",
                "ls": "None",
            },
        }

        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

        for ax_idx, (col, scale, ylabel, title_suffix) in enumerate(
            [
                (
                    self.f1_col,
                    100.0,
                    "Test Macro-F1 (%)",
                    "Macro-F1 vs. Label Scarcity",
                ),
                (
                    "R_hat",
                    1.0,
                    r"Nearest-Neighbor Distance $\hat{R}$",
                    "Coverage Distance vs. Label Scarcity",
                ),
            ]
        ):
            ax = axes[ax_idx]
            for method in ["baseline", "hems", "align_uniform"]:
                data = df_sub[df_sub["method"] == method]
                if data.empty:
                    continue
                st = method_styles[method]
                grouped = data.groupby("fraction")[col]
                means = grouped.mean() * scale
                stds = grouped.std() * scale

                xs = [x_pos[f] for f in means.index if f in x_pos]
                ys = [means[f] for f in means.index if f in x_pos]
                es = [stds[f] for f in means.index if f in x_pos]

                ax.errorbar(
                    xs,
                    ys,
                    yerr=es,
                    label=st["label"],
                    color=st["color"],
                    marker=st["marker"],
                    linestyle=st["ls"],
                    linewidth=2.2,
                    markersize=7.5,
                    capsize=4,
                )
                if st["ls"] != "None":
                    ax.fill_between(
                        xs,
                        np.array(ys) - np.array(es),
                        np.array(ys) + np.array(es),
                        color=st["color"],
                        alpha=0.15,
                    )

            ax.set_xticks([0, 1, 2])
            ax.set_xticklabels(["5%", "10%", "30%"])
            ax.set_xlim(-0.25, 2.25)
            ax.set_xlabel("Training Data Fraction")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{ds_label} ({arch_label}): {title_suffix}")
            ax.legend(frameon=True, facecolor="white", framealpha=0.9)
            ax.grid(True, linestyle="--", alpha=0.4)

        plt.tight_layout()
        if save:
            plt.savefig(
                os.path.join(
                    self.out_dir, f"scarcity_curves_{arch}_{dataset}.png"
                ),
                dpi=300,
                bbox_inches="tight",
            )
        plt.close(fig)

    def plot_coverage_vs_performance(
        self, dataset: str = "cifar10", arch: str = "resnet18", save: bool = True
    ) -> None:
        """Scatter plot: R_hat vs Test Macro-F1."""
        df_filtered = self.df[
            (self.df["arch"] == arch) & (self.df["dataset"] == dataset)
        ]
        if df_filtered.empty:
            return

        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

        for method in df_filtered["method"].unique():
            data = df_filtered[df_filtered["method"] == method]
            axes[0].scatter(
                data["R_hat"],
                data[self.f1_col] * 100.0,
                label=method.upper(),
                alpha=0.75,
                s=75,
            )

        corr, p_value = spearmanr(df_filtered["R_hat"], df_filtered[self.f1_col])
        axes[0].set_xlabel(r"Nearest-Neighbor Distance $\hat{R}$")
        axes[0].set_ylabel("Test Macro-F1 (%)")
        axes[0].set_title(
            f"{dataset.upper()} ({arch}): By Method\n"
            f"Spearman ρ = {corr:.3f} (p = {p_value:.4f})"
        )
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        regimes = df_filtered["regime"].unique()
        colors = plt.cm.tab10(np.linspace(0, 1, len(regimes)))

        for i, regime in enumerate(regimes):
            data = df_filtered[df_filtered["regime"] == regime]
            axes[1].scatter(
                data["R_hat"],
                data[self.f1_col] * 100.0,
                label=regime,
                alpha=0.75,
                s=75,
                color=colors[i],
            )

        axes[1].set_xlabel(r"Nearest-Neighbor Distance $\hat{R}$")
        axes[1].set_ylabel("Test Macro-F1 (%)")
        axes[1].set_title(f"{dataset.upper()} ({arch}): Colored by Regime")
        axes[1].legend(bbox_to_anchor=(1.03, 1), loc="upper left")
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        if save:
            plt.savefig(
                os.path.join(
                    self.out_dir, f"coverage_vs_perf_{arch}_{dataset}.png"
                ),
                dpi=300,
                bbox_inches="tight",
            )
        plt.close(fig)

    def plot_geometry_comparison(
        self, dataset: str = "cifar10", arch: str = "resnet18", save: bool = True
    ) -> None:
        """Compare key geometric metrics across all evaluated methods with clean x-axis mean labels."""
        df_filtered = self.df[
            (self.df["arch"] == arch) & (self.df["dataset"] == dataset)
        ]
        if df_filtered.empty:
            return

        arch_label = "ResNet-18" if arch == "resnet18" else "MobileNetV2"
        ds_label = dataset.upper().replace("CIFAR", "CIFAR-")

        metrics = ["effective_rank", "R_hat", "H_hat_M", "inter_intra_ratio"]
        titles = [
            "Effective Rank",
            r"Nearest-Neighbor Distance ($\hat{R}$)",
            r"Quantization Entropy ($\hat{H}_M$)",
            "Inter/Intra Class Distance Ratio",
        ]
        pretty_names = {
            "baseline": "Baseline",
            "hems": "HEMS",
            "align_uniform": "Align+Uniform",
            "logit_adj": "Logit Adj.*",
        }

        methods = [
            m
            for m in ["baseline", "hems", "align_uniform", "logit_adj"]
            if m in df_filtered["method"].unique()
        ]
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
        axes = axes.flatten()

        palette = ["#66C2A5", "#FC8D62", "#8DA0CB", "#E78AC3"]

        for idx, (metric, title) in enumerate(zip(metrics, titles)):
            ax = axes[idx]
            data_to_plot = [
                df_filtered[df_filtered["method"] == m][metric].dropna().values
                for m in methods
            ]
            xtick_labels = [
                (
                    f"{pretty_names.get(m, m)}\n(μ = {np.mean(d):.2f})"
                    if len(d) > 0
                    else pretty_names.get(m, m)
                )
                for m, d in zip(methods, data_to_plot)
            ]

            bp = ax.boxplot(
                data_to_plot,
                labels=xtick_labels,
                patch_artist=True,
                widths=0.48,
                medianprops=dict(color="#222222", linewidth=1.8),
                boxprops=dict(linewidth=1.2),
                whiskerprops=dict(linewidth=1.2),
                capprops=dict(linewidth=1.2),
            )
            for patch, color in zip(bp["boxes"], palette[: len(methods)]):
                patch.set_facecolor(color)
                patch.set_alpha(0.85)

            ax.set_ylabel(title)
            ax.set_title(f"{ds_label} ({arch_label}): {title}")
            ax.tick_params(axis="x", labelsize=10.5)
            ax.grid(True, linestyle="--", alpha=0.4)

        plt.tight_layout()
        if save:
            plt.savefig(
                os.path.join(
                    self.out_dir, f"geometry_comp_{arch}_{dataset}.png"
                ),
                dpi=300,
                bbox_inches="tight",
            )
        plt.close(fig)

    def statistical_tests(
        self, dataset: str = "cifar10", arch: str = "resnet18"
    ) -> pd.DataFrame:
        """Perform paired t-test and Wilcoxon signed-rank test (HEMS vs Baseline) aligned by seed."""
        df_filtered = self.df[
            (self.df["arch"] == arch) & (self.df["dataset"] == dataset)
        ]
        results = []

        for regime in df_filtered["regime"].unique():
            sub = df_filtered[df_filtered["regime"] == regime]
            base_df = sub[sub["method"] == "baseline"].set_index("seed")
            hems_df = sub[sub["method"] == "hems"].set_index("seed")

            common_seeds = sorted(
                list(set(base_df.index).intersection(set(hems_df.index)))
            )
            if len(common_seeds) < 2:
                continue

            b_acc = base_df.loc[common_seeds, self.acc_col].values * 100.0
            h_acc = hems_df.loc[common_seeds, self.acc_col].values * 100.0
            b_f1 = base_df.loc[common_seeds, self.f1_col].values * 100.0
            h_f1 = hems_df.loc[common_seeds, self.f1_col].values * 100.0

            t_acc, p_t_acc = ttest_rel(h_acc, b_acc)
            t_f1, p_t_f1 = ttest_rel(h_f1, b_f1)

            try:
                _, p_w_acc = wilcoxon(h_acc - b_acc)
            except ValueError:
                p_w_acc = np.nan

            try:
                _, p_w_f1 = wilcoxon(h_f1 - b_f1)
            except ValueError:
                p_w_f1 = np.nan

            results.append(
                {
                    "arch": arch,
                    "dataset": dataset,
                    "regime": regime,
                    "n_seeds": len(common_seeds),
                    "base_acc": f"{b_acc.mean():.2f} ± {b_acc.std(ddof=1):.2f}",
                    "hems_acc": f"{h_acc.mean():.2f} ± {h_acc.std(ddof=1):.2f}",
                    "delta_acc_pp": round(float((h_acc - b_acc).mean()), 2),
                    "p_ttest_acc": round(float(p_t_acc), 4),
                    "p_wilcoxon_acc": (
                        round(float(p_w_acc), 4) if not np.isnan(p_w_acc) else np.nan
                    ),
                    "base_f1": f"{b_f1.mean():.2f} ± {b_f1.std(ddof=1):.2f}",
                    "hems_f1": f"{h_f1.mean():.2f} ± {h_f1.std(ddof=1):.2f}",
                    "delta_f1_pp": round(float((h_f1 - b_f1).mean()), 2),
                    "p_ttest_f1": round(float(p_t_f1), 4),
                    "p_wilcoxon_f1": (
                        round(float(p_w_f1), 4) if not np.isnan(p_w_f1) else np.nan
                    ),
                }
            )

        df_res = pd.DataFrame(results)
        if not df_res.empty:
            print(f"\n{'=' * 75}")
            print(
                f"PAIRED STATISTICAL TESTS (HEMS vs BASELINE): "
                f"{arch.upper()} | {dataset.upper()}"
            )
            print(f"{'=' * 75}")
            print(df_res.to_string(index=False))
            df_res.to_csv(
                os.path.join(self.out_dir, f"stats_{arch}_{dataset}.csv"),
                index=False,
            )
        return df_res

    def generate_full_summary_and_latex(
        self, dataset: str = "cifar10", arch: str = "resnet18"
    ) -> pd.DataFrame:
        """Generate mean ± std summary across all methods and export ready-to-paste LaTeX table."""
        df_filtered = self.df[
            (self.df["arch"] == arch) & (self.df["dataset"] == dataset)
        ].copy()
        if df_filtered.empty:
            return pd.DataFrame()

        df_filtered["acc_pct"] = df_filtered[self.acc_col] * 100.0
        df_filtered["f1_pct"] = df_filtered[self.f1_col] * 100.0

        metrics = [
            "acc_pct",
            "f1_pct",
            "effective_rank",
            "R_hat",
            "H_hat_M",
            "inter_intra_ratio",
        ]
        avail_metrics = [m for m in metrics if m in df_filtered.columns]

        grouped = df_filtered.groupby(["regime", "method"])[avail_metrics].agg(
            ["mean", "std"]
        )
        grouped.to_csv(
            os.path.join(self.out_dir, f"summary_raw_{arch}_{dataset}.csv")
        )

        formatted_rows = []
        for (regime, method), row in grouped.iterrows():
            entry = {"Regime": regime, "Method": method}
            for m in avail_metrics:
                mean_val = row[(m, "mean")]
                std_val = row[(m, "std")]
                fmt = (
                    ".2f"
                    if m in ("acc_pct", "f1_pct", "effective_rank")
                    else ".3f"
                )
                entry[m] = f"{mean_val:{fmt}} ± {std_val:{fmt}}"
            formatted_rows.append(entry)

        df_fmt = pd.DataFrame(formatted_rows)
        latex_str = df_fmt.to_latex(index=False, escape=False)
        latex_path = os.path.join(self.out_dir, f"table_{arch}_{dataset}.tex")
        with open(latex_path, "w", encoding="utf-8") as f:
            f.write(latex_str)
        print(f"\n📄 LaTeX table saved to {latex_path}")
        return df_fmt

    def run_all_analysis(self) -> None:
        """Execute full analysis pipeline across all architectures and datasets."""
        for arch in self.architectures:
            for dataset in self.datasets:
                sub = self.df[
                    (self.df["arch"] == arch) & (self.df["dataset"] == dataset)
                ]
                if sub.empty:
                    continue

                print(f"\n{'#' * 75}")
                print(
                    f"ANALYZING: ARCH={arch.upper()} | DATASET={dataset.upper()}"
                )
                print(f"{'#' * 75}")

                self.plot_scarcity_curves(dataset=dataset, arch=arch, save=True)
                self.plot_coverage_vs_performance(
                    dataset=dataset, arch=arch, save=True
                )
                self.plot_geometry_comparison(
                    dataset=dataset, arch=arch, save=True
                )
                self.statistical_tests(dataset=dataset, arch=arch)
                self.generate_full_summary_and_latex(
                    dataset=dataset, arch=arch
                )


if __name__ == "__main__":
    final_files = sorted(glob.glob("./results/results_final_*.csv"))
    inter_files = sorted(glob.glob("./results/results_intermediate_*.csv"))

    if final_files:
        target_csv = final_files[-1]
    elif inter_files:
        target_csv = inter_files[-1]
    else:
        raise FileNotFoundError(
            "No results CSV found in ./results/. Run main_experiment.py first."
        )

    print(f"Loading results from: {target_csv}")
    visualizer = ResultVisualizer(target_csv)
    visualizer.run_all_analysis()