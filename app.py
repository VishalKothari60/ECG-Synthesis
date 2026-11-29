"""Gradio demo: generate synthetic ECG beats of a chosen class (Iteration 9).

    python app.py                 # http://127.0.0.1:7860
    python app.py --share         # public link (e.g. on Colab)

Needs the processed dataset (scripts/build_dataset.py) and at least one generator
checkpoint (config: augmentation.gan_checkpoint / vae_checkpoint).
"""

import argparse
import sys
import tempfile
from pathlib import Path

import gradio as gr
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.demo.core import CLASS_LABELS, CLASS_NAMES, WARNING, DemoBackend, summary_markdown  # noqa: E402
from src.utils.config import load_config  # noqa: E402

RESULT_FIGURES = [
    ("experiments/augmentation_comparison.png", "Classifier on unseen patients: augmentation methods, 5 seeds"),
    ("fidelity/class_means.png", "Class means: real vs VAE vs GAN vs SMOTE"),
    ("fidelity/examples.png", "Example beats per source"),
    ("privacy/presence_disclosure.png", "Presence-disclosure attack"),
    ("privacy/dcr_histograms.png", "Distance to the closest training beat"),
]

INTRO = """# Synthetic ECG heartbeats
Conditional generative models trained on MIT-BIH (inter-patient split) generate single heartbeats of a
chosen AAMI class. Pick a generator and a class, then generate. Each batch is checked by a classifier
trained on real beats only and by a nearest-neighbour search against real training beats.
"""


def build(cfg: dict) -> gr.Blocks:
    backend = DemoBackend.from_config(cfg)
    max_beats = cfg["demo"]["max_beats"]
    out_dir = Path(tempfile.mkdtemp(prefix="ecg_demo_"))

    def generate(generator, cls_label, n, seed):
        cls_name = cls_label[0]
        seed = int(seed) if seed is not None else 0  # an emptied Number box sends None
        res = backend.run(generator, cls_name, int(n), seed)
        path = out_dir / f"synthetic_{cls_name}_{seed}.csv"
        path.write_text(res.csv, encoding="utf-8")
        fig = res.figure
        plt.close(fig)  # gradio renders the Figure object; drop it from pyplot's registry
        return fig, summary_markdown(res, cls_name), str(path)

    with gr.Blocks(title="Synthetic ECG beats") as demo:
        gr.Markdown(INTRO)
        gr.Markdown(f"> ⚠️ **{WARNING}**")
        with gr.Tab("Generate"):
            with gr.Row():
                with gr.Column(scale=1):
                    generator = gr.Dropdown(list(backend.generators), value=next(iter(backend.generators)),
                                            label="Generator")
                    cls = gr.Radio([CLASS_LABELS[c] for c in CLASS_NAMES], value=CLASS_LABELS["V"],
                                   label="Beat class")
                    n = gr.Slider(1, max_beats, value=16, step=1, label="Number of beats")
                    seed = gr.Number(value=0, precision=0, label="Seed")
                    btn = gr.Button("Generate", variant="primary")
                with gr.Column(scale=3):
                    plot = gr.Plot(label="Generated beats")
                    summary = gr.Markdown()
                    csv = gr.File(label="Download beats (CSV, marked synthetic)")
            btn.click(generate, [generator, cls, n, seed], [plot, summary, csv])
            demo.load(generate, [generator, cls, n, seed], [plot, summary, csv])
        with gr.Tab("Project results"):
            fig_root = cfg["paths"]["figures"]
            shown = [(fig_root / p, caption) for p, caption in RESULT_FIGURES if (fig_root / p).exists()]
            if not shown:
                gr.Markdown("No result figures yet - run the evaluation scripts first.")
            for path, caption in shown:
                gr.Markdown(f"### {caption}")
                gr.Image(str(path), show_label=False, interactive=False)
    return demo


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--share", action="store_true", help="create a public gradio.live link")
    p.add_argument("--port", type=int, default=None,
                   help="default: first free port from 7860 (or $GRADIO_SERVER_PORT)")
    args = p.parse_args()
    cfg = load_config(args.config)
    build(cfg).launch(share=args.share, server_port=args.port,
                      allowed_paths=[str(cfg["paths"]["figures"])])


if __name__ == "__main__":
    main()
