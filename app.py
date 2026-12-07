import gradio as gr
from pipeline import run


def toggle_reference_voice(use_input_as_ref: bool):
    return gr.update(visible=not use_input_as_ref)


def process(audio, direction, nllb_model, use_input_as_ref, reference_audio):
    if audio is None:
        raise gr.Error("Please upload or record an audio file.")

    if use_input_as_ref:
        ref_label = "input"
        ref_path = None
    elif reference_audio is not None:
        ref_label = "upload"
        ref_path = str(reference_audio)
    else:
        ref_label = "default"
        ref_path = None

    print(
        "Audio input:", audio,
        "| Direction:", direction,
        "| NLLB:", nllb_model,
        "| Ref:", ref_label,
    )
    try:
        return run(
            str(audio),
            nllb_variant=nllb_model,
            use_input_as_ref=use_input_as_ref,
            direction=direction,
            ref_audio=ref_path,
        )
    except ValueError as e:
        raise gr.Error(str(e)) from e


with gr.Blocks(title="Local Voice Translator") as demo:
    gr.Markdown(
        "## Local Voice Translator\n"
        "Bidirectional English ↔ Korean speech translation, running locally. "
        "Clone from your source clip, upload a separate reference, or use the built-in default."
    )
    with gr.Row():
        with gr.Column():
            with gr.Row():
                source_audio = gr.Audio(
                    sources=["upload", "microphone"],
                    type="filepath",
                    label="Source audio",
                )
                reference_audio = gr.Audio(
                    sources=["upload", "microphone"],
                    type="filepath",
                    label="Reference voice (~5–15s; empty uses built-in default)",
                    visible=False,
                )
            direction = gr.Dropdown(
                choices=[
                    ("English → Korean", "en_to_ko"),
                    ("Korean → English", "ko_to_en"),
                ],
                value="en_to_ko",
                label="Direction",
            )
            nllb_model = gr.Dropdown(
                choices=[
                    ("Original NLLB", "original"),
                    ("A14 Fine-Tuned NLLB", "a14"),
                ],
                value="original",
                label="Translation model",
            )
            use_input_as_ref = gr.Checkbox(
                label="Use input audio as voice reference",
                value=True,
            )
            submit = gr.Button("Submit", variant="primary")

        with gr.Column():
            source_transcript = gr.Textbox(
                label="Source transcript",
                lines=8,
                max_lines=12,
            )
            translation = gr.Textbox(
                label="Translation",
                lines=8,
                max_lines=12,
            )
            translated_speech = gr.Audio(label="Translated speech")

    use_input_as_ref.change(
        toggle_reference_voice,
        inputs=use_input_as_ref,
        outputs=reference_audio,
    )
    demo.load(
        toggle_reference_voice,
        inputs=use_input_as_ref,
        outputs=reference_audio,
    )
    submit.click(
        process,
        inputs=[source_audio, direction, nllb_model, use_input_as_ref, reference_audio],
        outputs=[source_transcript, translation, translated_speech],
    )

demo.launch(server_name="127.0.0.1", share=False)