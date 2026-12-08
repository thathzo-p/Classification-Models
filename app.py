"""Cat or Dog? — blue/red Gradio app for your existing EfficientNet-B0 weights.

Keep Classify_DvsC.pt beside app.py, then run: python app.py
Install if needed: python -m pip install gradio torch torchvision pillow
No training happens in this app. The 90% threshold flags uncertainty only;
it cannot reliably reject unrelated images that get a high model score.
"""
import inspect
import logging
import math
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parent / "CatvsDog-EfficientNet-B0.pt"
CONFIDENCE_THRESHOLD = 0.90

# All styling is in this file. No separate HTML or CSS files are needed.
CSS = """
body, .gradio-container {background:#f5f7fc !important;}
.gradio-container {max-width:1040px !important;margin:auto !important;
    padding:24px 26px !important;color:#15223b !important;
    font-family:Inter,ui-sans-serif,system-ui,sans-serif !important;}
#pet-header,#pet-intro,#result-card,#pet-footer,.panel-heading,.pet-note {
    background:transparent !important;border:0 !important;padding:0 !important;}
.pet-nav {display:flex;align-items:center;gap:12px;padding:16px 0 22px;
    border-bottom:1px solid #e4eaf4;color:#15223b;}
.pet-logo {display:grid;place-items:center;width:42px;height:42px;
    border-radius:13px;background:#245bdf;color:white;font-size:23px;}
.pet-brand {font-size:21px;font-weight:700;letter-spacing:-.5px;}
.pet-brand span {color:#dc3549;}
.pet-tag {font-size:12px;color:#64748b;margin-left:6px;
    padding-left:16px;border-left:1px solid #dce4f1;}
.pet-intro {padding:24px 0 16px;}
.pet-eyebrow {font-size:11px;font-weight:700;letter-spacing:1.5px;color:#245bdf;}
.pet-intro h1 {color:#15223b !important;font-size:38px !important;line-height:1.2;
    letter-spacing:-1.3px;font-weight:700 !important;margin:10px 0 !important;}
.pet-intro h1 span {color:#245bdf;}
.pet-intro p {color:#64748b !important;margin:0 !important;font-size:14px;}
#pet-grid {gap:22px !important;align-items:stretch;}
#upload-panel,#prediction-panel {padding:24px !important;background:#fff !important;
    border:1px solid #e4eaf4 !important;border-radius:20px !important;
    box-shadow:0 8px 28px rgba(16,35,84,.035);gap:16px !important;min-width:0;}
.pet-panel-title {display:flex;align-items:center;gap:10px;
    font-size:15px;font-weight:600;color:#15223b;margin:0;}
.pet-number {border-radius:8px;background:#edf3ff;color:#245bdf;
    font-size:12px;padding:5px 9px;}
#pet-image {border:1.5px dashed #cedaf0 !important;border-radius:14px !important;
    background:#f7f9ff !important;overflow:hidden;transition:border-color .2s;}
#pet-image:hover {border-color:#245bdf !important;}
#pet-image .wrap,#pet-image .image-container,#pet-image .upload-container {
    background:#f7f9ff !important;}
#pet-image img {object-fit:contain !important;}
#pet-image :is(label,span,p) {color:#50617d;}
#pet-image :is(button,input):focus-visible {outline:2px solid #245bdf;outline-offset:3px;}
#pet-actions {gap:10px !important;}
#predict-button {background:#dc3549 !important;background-image:none !important;
    color:white !important;border:0 !important;border-radius:11px !important;
    min-height:48px !important;font-weight:600;transition:transform .2s,box-shadow .2s,background .2s;}
#predict-button:not(:disabled):hover {background:#c7263b !important;transform:translateY(-2px);
    box-shadow:0 7px 18px rgba(220,53,73,.20);}
#predict-button:not(:disabled):active {transform:translateY(0);}
#clear-button {background:white !important;color:#64748b !important;
    border:1px solid #e4eaf4 !important;border-radius:11px !important;
    min-height:48px !important;transition:background .2s;}
#clear-button:not(:disabled):hover {background:#f3f6fd !important;}
#predict-button:disabled,#clear-button:disabled {opacity:.55;}
.pet-result {min-height:290px;display:flex;flex-direction:column;align-items:center;
    justify-content:center;text-align:center;padding:10px 4px;animation:pet-reveal .32s ease both;}
.pet-result-icon {width:64px;height:64px;border-radius:20px;background:#edf3ff;
    display:grid;place-items:center;color:#245bdf;font-size:30px;margin-bottom:16px;}
.pet-result.uncertain .pet-result-icon {background:#fff0f2;color:#c5283d;}
.pet-result h2 {font-size:27px !important;line-height:1.25;letter-spacing:-.7px;
    color:#15223b !important;margin:0 0 9px !important;font-weight:650 !important;}
.pet-result p {font-size:13px !important;color:#64748b !important;
    max-width:285px;margin:0 !important;line-height:1.6;}
.pet-status {font-size:10px;letter-spacing:1.3px;text-transform:uppercase;
    color:#245bdf;margin-bottom:7px;font-weight:650;}
.pet-scores {width:100%;margin-top:20px;text-align:left;}
.pet-score-label {display:flex;justify-content:space-between;gap:12px;
    font-size:12px;color:#334155;margin:12px 0 6px;}
.pet-score-label strong {font-variant-numeric:tabular-nums;font-weight:500;}
.pet-track {height:7px;background:#edf1f8;border-radius:10px;overflow:hidden;}
.pet-fill {height:100%;background:#245bdf;border-radius:10px;
    transform-origin:left;animation:pet-grow .55s ease both;}
.pet-fill.secondary {background:#a9bef0;}
.pet-disclaimer {font-size:12px;color:#64748b;padding-top:16px;
    border-top:1px solid #e4eaf4;line-height:1.6;}
.pet-small {font-size:12px;color:#64748b;text-align:center;}
.pet-footer {display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;
    color:#74829a;font-size:12px;margin:8px 2px 16px;}
.pet-bottomline {height:3px;border-radius:4px;background:linear-gradient(90deg,
    #245bdf 0%,#245bdf 65%,#dc3549 65%,#dc3549 100%);}
.pet-spinner {width:26px;height:26px;border:3px solid #d6e2fc;border-top-color:#245bdf;
    border-radius:50%;animation:pet-spin .8s linear infinite;}
@keyframes pet-reveal {from{opacity:0;transform:translateY(7px)}to{opacity:1;transform:translateY(0)}}
@keyframes pet-grow {from{transform:scaleX(0)}to{transform:scaleX(1)}}
@keyframes pet-spin {to{transform:rotate(360deg)}}
@media(max-width:650px){.gradio-container{padding:12px !important;}
    .pet-intro h1{font-size:30px !important;} .pet-tag{display:none;}
    #upload-panel,#prediction-panel{padding:18px !important;}
    .pet-result{min-height:235px;} #pet-grid{flex-direction:column !important;}}
@media(prefers-reduced-motion:reduce){.gradio-container *{
    animation:none !important;transition:none !important;}}
"""

HEADER = """
<div class="pet-nav"><div class="pet-logo" aria-hidden="true">🐾</div>
<div class="pet-brand">Cat <span>or</span> Dog?</div>
<span class="pet-tag">Image classifier</span></div>
"""
INTRO = """
<div class="pet-intro"><div class="pet-eyebrow">A LITTLE CURIOSITY. ONE PICTURE.</div>
<h1>Meet your <span>photo’s match.</span></h1>
<p>Choose a cat or dog photo. Let your model take a look.</p></div>
"""
EMPTY = """
<div class="pet-result" role="status"><div class="pet-result-icon" aria-hidden="true">✧</div>
<h2>Ready when you are.</h2><p>Choose a picture, then click Predict.</p></div>
"""
READY = """
<div class="pet-result" role="status"><div class="pet-result-icon" aria-hidden="true">✓</div>
<h2>Picture ready.</h2><p>Click Predict to see what your model thinks.</p></div>
"""
BUSY = """
<div class="pet-result" role="status"><div class="pet-result-icon"><div class="pet-spinner" aria-hidden="true"></div></div>
<h2>Taking a look…</h2><p>Checking your picture.</p></div>
"""
UNCERTAIN = """
<div class="pet-result uncertain" role="status"><div class="pet-result-icon" aria-hidden="true">?</div>
<h2>Not quite sure.</h2><p>Please try a clearer picture of a cat or dog.</p></div>
"""
ERROR = """
<div class="pet-result uncertain" role="alert"><div class="pet-result-icon" aria-hidden="true">!</div>
<h2>Couldn’t finish.</h2><p>Try another picture. If the problem continues, check the terminal for details.</p></div>
"""


def result_html(dog_score):
    """Only show scores after a prediction passes the uncertainty threshold."""
    if not math.isfinite(dog_score) or not 0 <= dog_score <= 1:
        raise ValueError("The model returned an invalid score.")
    cat_score = 1.0 - dog_score
    if max(cat_score, dog_score) < CONFIDENCE_THRESHOLD:
        return UNCERTAIN
    is_dog = dog_score > 0.5
    label, other = ("Dog", "Cat") if is_dog else ("Cat", "Dog")
    score, other_score = (dog_score, cat_score) if is_dog else (cat_score, dog_score)
    icon = "🐶" if is_dog else "🐱"
    return f"""
    <div class="pet-result" role="status">
      <div class="pet-result-icon" aria-hidden="true">{icon}</div>
      <span class="pet-status">Model prediction</span>
      <h2>Looks like a {label.lower()}.</h2>
      <div class="pet-scores" aria-label="Model scores">
        <div class="pet-score-label"><span>{label}</span><strong>{score:.1%}</strong></div>
        <div class="pet-track"><div class="pet-fill" style="width:{score * 100:.2f}%"></div></div>
        <div class="pet-score-label"><span>{other}</span><strong>{other_score:.1%}</strong></div>
        <div class="pet-track"><div class="pet-fill secondary" style="width:{other_score * 100:.2f}%"></div></div>
      </div>
    </div>
    """


def load_predictor():
    # Imports are kept here so rendering helpers can be checked without model dependencies.
    import torch
    import torch.nn as nn
    from torchvision import models, transforms

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model missing: {MODEL_PATH}\n"
            f"Put {MODEL_PATH.name} beside app.py. An .ipynb notebook is not the weights file."
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.efficientnet_b0(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(0.3), nn.Linear(model.classifier[1].in_features, 128),
        nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 1),
    )
    state = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model = model.to(device).eval()
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    def predict(image):
        if image is None:
            return EMPTY
        tensor = preprocess(image.convert("RGB")).unsqueeze(0).to(device)
        with torch.inference_mode():
            dog_score = torch.sigmoid(model(tensor)).item()
        return result_html(dog_score)

    return predict


def build_app(predict):
    import gradio as gr

    theme = gr.themes.Soft(
        primary_hue="blue", secondary_hue="red", neutral_hue="slate",
    )
    # Gradio 6 accepts app styling at launch; Gradio 5 accepts it on Blocks.
    at_launch = "css" in inspect.signature(gr.Blocks.launch).parameters
    style_options = {"css": CSS, "theme": theme}
    with gr.Blocks(title="Cat or Dog?", **({} if at_launch else style_options)) as app:
        gr.HTML(HEADER, elem_id="pet-header")
        gr.HTML(INTRO, elem_id="pet-intro")
        with gr.Row(elem_id="pet-grid"):
            with gr.Column(scale=1, min_width=280, elem_id="upload-panel"):
                gr.HTML('<div class="pet-panel-title"><span class="pet-number">01</span>Your picture</div>', elem_classes=["panel-heading"])
                image = gr.Image(
                    type="pil", sources=["upload"], label="Choose a picture",
                    show_label=False, height=280, interactive=True, elem_id="pet-image",
                )
                gr.HTML('<div class="pet-small">Choose a clear photo of one cat or dog.</div>')
                with gr.Row(elem_id="pet-actions"):
                    predict_button = gr.Button("✦  Predict  →", variant="primary", scale=3, min_width=140, elem_id="predict-button")
                    clear_button = gr.Button("Clear", scale=1, min_width=80, elem_id="clear-button")
            with gr.Column(scale=1, min_width=280, elem_id="prediction-panel"):
                gr.HTML('<div class="pet-panel-title"><span class="pet-number">02</span>The result</div>', elem_classes=["panel-heading"])
                result = gr.HTML(EMPTY, elem_id="result-card")
                gr.HTML(
                    f'<div class="pet-disclaimer">ⓘ Scores below {CONFIDENCE_THRESHOLD:.0%} are marked uncertain. '
                    'Other objects can still be misclassified, even with a high score.</div>',
                    elem_classes=["pet-note"],
                )
        gr.HTML('<div class="pet-footer"><span>Powered by your EfficientNet-B0 model</span><span>Cat / Dog classification</span></div><div class="pet-bottomline"></div>', elem_id="pet-footer")

        # Disable input controls while inference runs so a new photo cannot inherit an old result.
        controls = [image, predict_button, clear_button]

        def begin():
            return BUSY, *(gr.update(interactive=False) for _ in controls)

        def finish(photo):
            try:
                html = predict(photo)
            except Exception:
                logging.exception("Image prediction failed")
                html = ERROR
            return html, *(gr.update(interactive=True) for _ in controls)

        predict_button.click(
            begin, outputs=[result, *controls], queue=False,
        ).then(
            finish, inputs=image, outputs=[result, *controls], concurrency_limit=1,
        )
        image.upload(lambda: READY, outputs=result, queue=False)
        image.clear(lambda: EMPTY, outputs=result, queue=False)
        clear_button.click(lambda: (None, EMPTY), outputs=[image, result], queue=False)

    return app, style_options if at_launch else {}


if __name__ == "__main__":
    app, launch_style = build_app(load_predictor())
    app.launch(
        server_name="127.0.0.1", server_port=7860,
        inbrowser=True, share=False, **launch_style,
    )
