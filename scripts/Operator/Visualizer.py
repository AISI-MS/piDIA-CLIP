"""Optional TensorBoard score distribution."""
import matplotlib.pyplot as plt
import numpy as np


class Visualizer:
    def plotScoreDistribution(self, score, label, threshold):
        # Prepare data for plotting
        scores_0 = [s for s, l in zip(score, label) if l == 0]
        scores_1 = [s for s, l in zip(score, label) if l == 1]

        score_min = min(score)
        score_max = max(score)

        interval_size = (score_max - score_min) / 100  # Define the size of each interval
        if interval_size == 0:
            interval_size = 1e-6  # 防止除零，即使分布极窄
        intervals = np.arange(score_min, score_max + interval_size, interval_size)
        # Count occurrences in each interval
        count_0, _ = np.histogram(scores_0, bins=intervals)
        count_1, _ = np.histogram(scores_1, bins=intervals)
        bin_centers = (intervals[:-1] + intervals[1:]) / 2

        # Create the plot
        fig = plt.figure(figsize=(10, 6))
        plt.plot(bin_centers, count_0, label='Label 0', color='blue')
        plt.plot(bin_centers, count_1, label='Label 1', color='orange')

        # Add threshold line
        plt.axvline(x=threshold, color='red', linestyle='--', label=f'Threshold = {threshold:.2f}')

        # Add labels and title
        plt.xlabel('Score')
        plt.ylabel('Count')
        plt.title('Score Distribution by Label')
        plt.legend()
        plt.grid()

        plt.close()
        return fig
