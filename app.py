from __future__ import annotations

import os

import gradio as gr

from src.predict import predict_label


def classify(text: str):
    if not text.strip():
        return "Enter an r/soccer post or comment first.", "", ""
    result = predict_label(text)
    probabilities = result.get("probabilities", {})
    if probabilities:
        detail = "\n".join(f"{label}: {score:.3f}" for label, score in probabilities.items())
    else:
        detail = result.get("reason", "")
    return result["label"], f"{result['confidence']:.3f}", detail


with gr.Blocks(title="TakeMeter r/soccer") as demo:
    gr.Markdown("# TakeMeter: r/soccer")
    gr.Markdown("Classify soccer discourse as analysis, sourced report, hot take, or reaction.")
    text = gr.Textbox(
        label="Post or comment",
        lines=6,
        value="Liverpool are leaving Trent isolated because the right winger is pressing inside and nobody is covering the channel.",
    )
    button = gr.Button("Classify")
    label = gr.Textbox(label="Predicted label")
    confidence = gr.Textbox(label="Confidence")
    details = gr.Textbox(label="Model details", lines=6)
    button.click(classify, inputs=text, outputs=[label, confidence, details])
    text.submit(classify, inputs=text, outputs=[label, confidence, details])


if __name__ == "__main__":
    port = os.getenv("GRADIO_SERVER_PORT")
    launch_kwargs = {"server_name": "127.0.0.1"}
    if port:
        launch_kwargs["server_port"] = int(port)
    demo.launch(**launch_kwargs)
