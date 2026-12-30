import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Reads the files that run_all.sh saved in results/, prints the comparison tables and saves the charts in docs/charts/.

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
CHARTS_DIR = PROJECT_ROOT / "docs" / "charts"

BLUE = "#257de0"
ORANGE = "#f47230"
GRAY = "#666666"


def read_number(file_name, label):
    # Returns the first number after the label, or None if the file or the number is missing
    path = RESULTS_DIR / f"{file_name}.txt"
    if not path.exists():
        return None

    match = re.search(re.escape(label) + r"\D*?(-?\d+\.?\d*)", path.read_text(encoding="utf-8"))
    return float(match.group(1)) if match else None


def read_benchmark(model, label):
    # Each benchmark ran 3 times, the median ignores a run that was unusually slow or fast
    values = [read_number(f"benchmark_{model}_{i}", label) for i in (1, 2, 3)]
    values = [value for value in values if value is not None]
    return float(np.median(values)) if values else None


def divide(a, b):
    return a / b if a and b else None


def print_table(header, rows):
    # Each row is: name, number format, values
    print("\n| " + " | ".join(header) + " |")
    print("|---|" + "---:|" * (len(header) - 1))

    for name, number_format, values in rows:
        cells = ["-" if value is None else number_format.format(value) for value in values]
        print(f"| {name} | " + " | ".join(cells) + " |")

    print()


def save_chart(file_name, title, names, series, number_format):
    # series: {"legend name": one value for each name}
    if any(value is None for values in series.values() for value in values):
        print(f"Skipped {file_name}, some results are missing")
        return

    figure, axis = plt.subplots(figsize=(8, 1.2 + 0.45 * len(names) * len(series)))
    bar_height = 0.55 / len(series)
    positions = np.arange(len(names))

    for i, (label, values) in enumerate(series.items()):
        bars = axis.barh(
            positions + i * bar_height, values, bar_height * 0.92,
            label=label, color=[BLUE, ORANGE][i]
        )
        axis.bar_label(bars, fmt=number_format, padding=4)

    axis.set_yticks(positions + bar_height * (len(series) - 1) / 2, names)
    axis.invert_yaxis()
    axis.set_title(title, loc="left", pad=12)

    # The values are written next to the bars, so the x axis isn't needed
    axis.set_xticks([])
    axis.margins(x=0.12)
    axis.spines[["top", "right", "bottom"]].set_visible(False)
    axis.spines["left"].set_color(GRAY)
    axis.tick_params(left=False)

    if len(series) > 1:
        axis.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))

    figure.savefig(CHARTS_DIR / file_name, dpi=200, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved docs/charts/{file_name}")


def main():
    if not RESULTS_DIR.exists():
        raise FileNotFoundError(f"{RESULTS_DIR} not found, copy it from the Jetson first")

    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    # The last two configurations also use the CUDA preprocessing and postprocessing
    names = ["PyTorch FP32", "TensorRT FP32", "TensorRT FP16",
             "TensorRT FP32 + CUDA", "TensorRT FP16 + CUDA"]
    models = ["pytorch", "fp32", "fp16"]

    inference = [read_benchmark(model, "Inference only:") for model in models]
    memory = [read_benchmark(model, "GPU memory used:") for model in models]

    end_to_end = [read_benchmark(model, "End-to-end:") for model in models]
    end_to_end += [
        read_number(f"pipeline_{model}", "GPU pre/postprocessing + TensorRT:")
        for model in ("fp32", "fp16")
    ]

    accuracy = [
        read_number(f"accuracy_{model}", "mAP50-95:")
        for model in models + ["fp32_cuda", "fp16_cuda"]
    ]

    # CUDA doesn't change the inference itself, so it has no separate value there
    print_table(["Metric"] + names, [
        ("Inference latency (ms)", "{:.2f}", inference + [None, None]),
        ("Inference speedup", "{:.2f}x", [divide(inference[0], t) for t in inference] + [None, None]),
        ("End-to-end latency (ms)", "{:.2f}", end_to_end),
        ("End-to-end FPS", "{:.1f}", [divide(1000, t) for t in end_to_end]),
        ("End-to-end speedup", "{:.2f}x", [divide(end_to_end[0], t) for t in end_to_end]),
        ("GPU memory (MB)", "{:.0f}", memory + [None, None]),
        ("Accuracy (mAP50-95)", "{:.4f}", accuracy),
    ])

    steps = ["Preprocessing", "Postprocessing (FP32)", "Postprocessing (FP16)",
             "Full pipeline (FP32)", "Full pipeline (FP16)"]

    def read_steps(device):
        return [
            read_number("preprocessing", f"{device} preprocessing:"),
            read_number("postprocessing_fp32", f"{device} postprocessing:"),
            read_number("postprocessing_fp16", f"{device} postprocessing:"),
            read_number("pipeline_fp32", f"{device} pre/postprocessing + TensorRT:"),
            read_number("pipeline_fp16", f"{device} pre/postprocessing + TensorRT:"),
        ]

    cpu = read_steps("CPU")
    cuda = read_steps("GPU")

    print_table(["Step", "CPU (ms)", "CUDA (ms)", "Speedup"], [
        (step, "{:.2f}", [a, b, divide(a, b)]) for step, a, b in zip(steps, cpu, cuda)
    ])

    save_chart("inference_latency.png", "Inference latency in ms (lower is better)",
               names[:3], {"": inference}, "%.2f")
    save_chart("end_to_end_latency.png", "End-to-end latency in ms (lower is better)",
               names, {"": end_to_end}, "%.2f")
    save_chart("cpu_vs_cuda.png", "Processing time in ms, CPU vs CUDA (lower is better)",
               steps, {"CPU": cpu, "CUDA": cuda}, "%.2f")
    save_chart("gpu_memory.png", "GPU memory in MB (lower is better)",
               names[:3], {"": memory}, "%.0f")
    save_chart("accuracy.png", "Accuracy, mAP50-95 on COCO (higher is better)",
               names, {"": accuracy}, "%.4f")


if __name__ == "__main__":
    main()
