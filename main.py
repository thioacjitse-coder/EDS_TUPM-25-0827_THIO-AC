"""
=========================================================
AUTOMATED VEHICLE TELEMETRY ANALYTICS PIPELINE
=========================================================

Author:
Jitse Jewel M. Thio-ac

Project:
AUT-04: Steering Angle vs. Velocity

Title:
Automated Vehicle Telemetry Analytics for
High-Speed Steering Stability Assessment
Using Object-Oriented Python Pipelines
=========================================================
"""

# =====================================================
# IMPORT LIBRARIES
# =====================================================

import os
import time

import numpy as np
import pandas as pd

import plotly.express as px
import plotly.io as pio

from scipy.stats import skew

# =====================================================
# PLOTLY TEMPLATE
# =====================================================

pio.templates.default = "plotly_white"

# =====================================================
# TELEMETRY PIPELINE CLASS
# =====================================================

class TelemetryPipeline:

    # =================================================
    # INITIALIZATION
    # =================================================

    def __init__(self):

        self.dataset_path = "data/dataset_original.csv"

        self.raw_data = None
        self.filtered_data = None

        self.metrics = {}

        os.makedirs("outputs", exist_ok=True)

    # =================================================
    # STEP 1 — LOAD DATASET
    # =================================================

    def load_dataset(self):

        print("\n========================================")
        print("STEP 1 — LOADING DATASET")
        print("========================================")

        try:

            self.raw_data = pd.read_csv(self.dataset_path)

            print("[SUCCESS] Dataset loaded successfully.")
            print(f"Total Raw Records: {len(self.raw_data)}")

        except Exception as e:

            print(f"[ERROR] {e}")

    # =================================================
    # STEP 2 — CLEANING AND FILTERING
    # =================================================

    def clean_and_filter(self):

        print("\n========================================")
        print("STEP 2 — CLEANING AND FILTERING")
        print("========================================")

        df = self.raw_data.copy()

        # Remove duplicates
        df = df.drop_duplicates()

        # Convert numeric columns safely
        numeric_columns = [
            "speed_kmph",
            "steering_angle",
            "lane_deviation",
            "phone_usage"
        ]

        for column in numeric_columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

        # Remove missing rows
        df = df.dropna()

        # Clean behavior labels
        df["behavior_label"] = (
            df["behavior_label"]
            .astype(str)
            .str.strip()
            .str.title()
        )

        # =================================================
        # FINAL FILTER
        # =================================================
        # KEEP ONLY HIGH-SPEED RECORDS
        # =================================================

        self.filtered_data = df[
            df["speed_kmph"] > 80
        ].copy()

        print("[SUCCESS] Filtering completed.")
        print(f"Filtered High-Speed Records: {len(self.filtered_data)}")

        # Export cleaned dataset
        self.filtered_data.to_csv(
            "outputs/filtered_dataset.csv",
            index=False
        )

    # =================================================
    # STEP 3 — STATISTICAL ANALYTICS
    # =================================================

    def compute_statistics(self):

        print("\n========================================")
        print("STEP 3 — COMPUTING STATISTICS")
        print("========================================")

        df = self.filtered_data

        steering = df["steering_angle"].to_numpy()
        speed = df["speed_kmph"].to_numpy()

        # Steering metrics
        self.metrics["Mean Steering"] = np.mean(steering)
        self.metrics["Median Steering"] = np.median(steering)
        self.metrics["Steering Std Dev"] = np.std(steering)
        self.metrics["Steering Variance"] = np.var(steering)
        self.metrics["Steering Skewness"] = skew(steering)

        # Speed metrics
        self.metrics["Mean Speed"] = np.mean(speed)
        self.metrics["Median Speed"] = np.median(speed)
        self.metrics["Speed Std Dev"] = np.std(speed)
        self.metrics["Speed Variance"] = np.var(speed)
        self.metrics["Speed Skewness"] = skew(speed)

        # Pearson correlation
        self.metrics["Pearson Correlation"] = np.corrcoef(
            speed,
            steering
        )[0, 1]

        # Outlier detection
        q1 = np.percentile(steering, 25)
        q3 = np.percentile(steering, 75)

        iqr = q3 - q1

        lower = q1 - (1.5 * iqr)
        upper = q3 + (1.5 * iqr)

        outliers = steering[
            (steering < lower) |
            (steering > upper)
        ]

        self.metrics["Outliers"] = len(outliers)

        print("\n===== TELEMETRY METRICS =====")

        for key, value in self.metrics.items():

            if isinstance(value, float):

                print(f"{key}: {value:.4f}")

            else:

                print(f"{key}: {value}")

    # =================================================
    # UNIVERSAL GRAPH STYLE
    # =================================================

    def style_figure(self, fig):

        fig.update_layout(

            width=1700,
            height=950,

            paper_bgcolor="white",
            plot_bgcolor="white",

            font=dict(
                family="Arial",
                size=20,
                color="black"
            ),

            title=dict(
                font=dict(
                    size=28,
                    color="black"
                ),
                x=0.5
            ),

            legend=dict(
                font=dict(
                    size=18,
                    color="black"
                ),
                title=dict(
                    font=dict(
                        size=20,
                        color="black"
                    )
                )
            ),

            xaxis=dict(
                title_font=dict(
                    size=22,
                    color="black"
                ),
                tickfont=dict(
                    size=18,
                    color="black"
                ),
                showgrid=True,
                gridcolor="lightgray"
            ),

            yaxis=dict(
                title_font=dict(
                    size=22,
                    color="black"
                ),
                tickfont=dict(
                    size=18,
                    color="black"
                ),
                showgrid=True,
                gridcolor="lightgray"
            )
        )

        return fig

    # =================================================
    # STEP 4 — STATIC VISUALIZATIONS
    # =================================================

    def generate_static_visualizations(self):

        print("\n========================================")
        print("STEP 4 — STATIC VISUALIZATIONS")
        print("========================================")

        df = self.filtered_data

        # =================================================
        # FIGURE 2 — HISTOGRAM
        # =================================================

        fig1 = px.histogram(
            df,
            x="steering_angle",
            nbins=50,
            title="Figure 2 — Steering Angle Distribution Histogram"
        )

        fig1 = self.style_figure(fig1)

        fig1.write_image(
            "outputs/static_1_histogram.png"
        )

        # =================================================
        # FIGURE 3 — SCATTER MATRIX
        # =================================================

        fig2 = px.scatter(
            df,
            x="speed_kmph",
            y="steering_angle",
            color="behavior_label",
            opacity=0.75,
            title="Figure 3 — Velocity vs Steering Angle Scatter Matrix"
        )

        fig2.update_traces(
            marker=dict(
                size=8
            )
        )

        fig2 = self.style_figure(fig2)

        fig2.write_image(
            "outputs/static_2_scatter.png"
        )

        # =================================================
        # FIGURE 4 — BOXPLOT
        # =================================================

        fig3 = px.box(
            df,
            x="behavior_label",
            y="lane_deviation",
            color="behavior_label",
            points="outliers",
            title="Figure 4 — Lane Deviation Boxplot Distribution"
        )

        fig3 = self.style_figure(fig3)

        fig3.write_image(
            "outputs/static_3_boxplot.png"
        )

        # =================================================
        # FIGURE 5 — HEATMAP
        # =================================================

        fig4 = px.density_heatmap(
            df,
            x="speed_kmph",
            y="steering_angle",
            nbinsx=40,
            nbinsy=40,
            title="Figure 5 — Telemetry Density Heatmap"
        )

        fig4 = self.style_figure(fig4)

        fig4.write_image(
            "outputs/static_4_heatmap.png"
        )

        # =================================================
        # FIGURE 6 — PHONE USAGE
        # =================================================

        fig5 = px.histogram(
            df,
            x="phone_usage",
            color="behavior_label",
            barmode="group",
            title="Figure 6 — Phone Usage Histogram Analysis"
        )

        fig5 = self.style_figure(fig5)

        fig5.write_image(
            "outputs/static_5_phone.png"
        )

        print("[SUCCESS] Static visualizations generated.")

    # =================================================
    # STEP 5 — ANIMATIONS
    # =================================================

    def generate_animations(self):

        print("\n========================================")
        print("STEP 5 — ANIMATED VISUALIZATIONS")
        print("========================================")

        anim_df = self.filtered_data.head(100).copy()

        anim_df["sequence"] = range(len(anim_df))

        # =================================================
        # BUILD CUMULATIVE FRAMES
        # =================================================

        frames = []

        for i in range(len(anim_df)):

            temp = anim_df.iloc[:i + 1].copy()

            temp["frame"] = i

            frames.append(temp)

        cumulative_df = pd.concat(
            frames,
            ignore_index=True
        )

        # =================================================
        # FIGURE 7 — STEERING PATH
        # =================================================

        fig6 = px.scatter(
            cumulative_df,
            x="sequence",
            y="steering_angle",
            color="behavior_label",
            animation_frame="frame",
            title="Figure 7 — Dynamic Steering Path Simulation",
            range_x=[0, 100],
            range_y=[
                anim_df["steering_angle"].min() - 5,
                anim_df["steering_angle"].max() + 5
            ]
        )

        fig6.update_traces(
            marker=dict(
                size=12
            )
        )

        fig6 = self.style_figure(fig6)

        fig6.write_html(
            "outputs/anim_1_steering.html"
        )

        # =================================================
        # FIGURE 8 — VELOCITY PROGRESSION
        # =================================================

        fig7 = px.line(
            cumulative_df,
            x="sequence",
            y="speed_kmph",
            animation_frame="frame",
            title="Figure 8 — Real-Time Velocity Progression Simulation",
            range_x=[0, 100],
            range_y=[
                anim_df["speed_kmph"].min() - 5,
                anim_df["speed_kmph"].max() + 5
            ]
        )

        fig7.update_traces(
            line=dict(
                width=5
            )
        )

        fig7 = self.style_figure(fig7)

        fig7.write_html(
            "outputs/anim_2_velocity.html"
        )

        # =================================================
        # FIGURE 9 — LANE DEVIATION
        # =================================================

        fig8 = px.bar(
            cumulative_df,
            x="sequence",
            y="lane_deviation",
            color="behavior_label",
            animation_frame="frame",
            title="Figure 9 — Lane Deviation Timeline Simulation",
            range_x=[0, 100],
            range_y=[
                0,
                anim_df["lane_deviation"].max() + 0.5
            ]
        )

        fig8 = self.style_figure(fig8)

        fig8.write_html(
            "outputs/anim_3_lane.html"
        )

        print("[SUCCESS] Animations generated.")

    # =================================================
    # MASTER PIPELINE
    # =================================================

    def run_pipeline(self):

        start_time = time.time()

        self.load_dataset()

        if self.raw_data is None:

            print("[ERROR] Dataset loading failed.")
            return

        self.clean_and_filter()

        self.compute_statistics()

        self.generate_static_visualizations()

        self.generate_animations()

        end_time = time.time()

        print("\n========================================")
        print("PIPELINE EXECUTION FINISHED")
        print("========================================")

        print(
            f"Total Runtime: {end_time - start_time:.2f} seconds"
        )


# =====================================================
# MAIN EXECUTION
# =====================================================

if __name__ == "__main__":

    pipeline = TelemetryPipeline()

    pipeline.run_pipeline()