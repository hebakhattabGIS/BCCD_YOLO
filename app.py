import os
import tempfile

import gradio as gr
import pandas as pd
from ultralytics import YOLO

MODEL_PATH = "best.pt"   # trained weights, uploaded to the Space root
IMG_SIZE = 640           # use the size you trained with (BCCD images are 640x480)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"'{MODEL_PATH}' not found. Upload your trained weights to the root of this Space."
    )

model = YOLO(MODEL_PATH)
CLASS_NAMES = [model.names[i] for i in sorted(model.names)]
NAME_TO_ID = {v: k for k, v in model.names.items()}


def detect(image, conf, iou, classes_to_show, show_labels, show_conf):
    if image is None:
        raise gr.Error("Please upload an image first.")
    if not classes_to_show:
        raise gr.Error("Select at least one cell type to detect.")

    class_ids = [NAME_TO_ID[c] for c in classes_to_show]
    result = model.predict(
        image, conf=conf, iou=iou, imgsz=IMG_SIZE, classes=class_ids,
        max_det=1000, verbose=False,
    )[0]

    # result.plot() returns BGR; flip to RGB for display
    annotated = result.plot(labels=show_labels, conf=show_conf, line_width=2)[..., ::-1]

    rows = []
    for box in result.boxes:
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0])
        rows.append({
            "cell_type": model.names[int(box.cls)],
            "confidence": round(float(box.conf), 3),
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
        })
    details = pd.DataFrame(rows, columns=["cell_type", "confidence", "x1", "y1", "x2", "y2"])

    counts = (
        details["cell_type"].value_counts().reindex(classes_to_show, fill_value=0)
        .rename_axis("cell_type").reset_index(name="count")
    )
    total = int(counts["count"].sum())
    summary = f"**{total} cell(s) detected.** " + ", ".join(
        f"{r.cell_type}: {r.count}" for r in counts.itertuples()
    )
    if total == 0:
        summary = "**No cells detected.** Try lowering the confidence threshold."

    csv_path = os.path.join(tempfile.mkdtemp(), "detections.csv")
    details.to_csv(csv_path, index=False)

    return annotated, summary, counts, details, csv_path


example_dir = "examples"
examples = (
    [[os.path.join(example_dir, f)]
     for f in sorted(os.listdir(example_dir))
     if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    if os.path.isdir(example_dir) else None
)

with gr.Blocks(title="Blood Cell Detection") as demo:
    gr.Markdown(
        "# Blood Cell Detection (YOLOv8)\n"
        "Upload a microscope blood smear image to detect and count cells."
    )
    with gr.Row():
        with gr.Column(scale=1):
            input_img = gr.Image(type="pil", label="Blood smear image")
            classes = gr.CheckboxGroup(CLASS_NAMES, value=CLASS_NAMES, label="Cell types to detect")
            conf = gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="Confidence threshold")
            iou = gr.Slider(0.1, 0.95, value=0.5, step=0.05, label="Overlap (IoU) threshold")
            with gr.Row():
                show_labels = gr.Checkbox(value=True, label="Show labels")
                show_conf = gr.Checkbox(value=False, label="Show confidence")
            run_btn = gr.Button("Detect cells", variant="primary")
        with gr.Column(scale=2):
            output_img = gr.Image(label="Detections")
            summary = gr.Markdown()
            counts = gr.Dataframe(label="Cell counts", interactive=False)

    with gr.Accordion("Detection details", open=False):
        details = gr.Dataframe(interactive=False)
        csv_file = gr.File(label="Download detections (CSV)")

    gr.Markdown(
        "*Demo for educational purposes only. Not a diagnostic tool. Counts can be "
        "inaccurate, especially for overlapping cells.*"
    )

    inputs = [input_img, conf, iou, classes, show_labels, show_conf]
    outputs = [output_img, summary, counts, details, csv_file]
    run_btn.click(detect, inputs, outputs)

    if examples:
        gr.Examples(examples=examples, inputs=[input_img])

if __name__ == "__main__":
    demo.launch()
