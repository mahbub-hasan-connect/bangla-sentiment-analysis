"""Lay out the page with Gradio and connect the buttons to the models."""

import base64
import json
import re
from functools import partial

import gradio as gr

from webapp import render, texts
from webapp.classifiers import CLASSIFIER_KINDS, Classifier
from webapp.scores import TestScores, load_scores

MAX_CHARACTERS = 500
FULL_MODEL_KEY = "banglabert"
BANGLA_LETTER = re.compile("[\u0985-\u09b9\u09ce\u09dc-\u09df]")

# Which characters each font file covers, so the browser picks the right one.
FONT_RANGES = {
    "bengali": "U+0951-0952, U+0964-0965, U+0980-09FE, U+200C-200D, U+20B9, U+25CC",
    "latin": "U+0000-00FF, U+2000-200B, U+2010-206F, U+20AC",
}
FONT_WEIGHTS = (400, 600, 700)

COUNT_CHARACTERS = "(comment) => window.characterCount(comment)"


def _font_css() -> str:
    """Put the fonts inside the CSS, so the page needs no other website to look right."""
    rules = []
    for script, characters in FONT_RANGES.items():
        for weight in FONT_WEIGHTS:
            path = render.STATIC / "fonts" / f"hind-siliguri-{script}-{weight}-normal.woff2"
            data = base64.b64encode(path.read_bytes()).decode("ascii")
            rules.append(
                "@font-face { font-family: 'Hind Siliguri'; font-display: swap; "
                f"font-weight: {weight}; unicode-range: {characters}; "
                f"src: url(data:font/woff2;base64,{data}) format('woff2'); }}"
            )
    return "\n".join(rules)


def _head_html() -> str:
    """The styles, and the script for the two switches and the character counter.

    They go in the page head because Gradio rewrites the selectors in its "css" option.
    """
    settings = {"placeholder": texts.INPUT_PLACEHOLDER._asdict(), "maxCharacters": MAX_CHARACTERS}
    styles = (render.STATIC / "style.css").read_text(encoding="utf-8")
    script = (render.STATIC / "page.js").read_text(encoding="utf-8")
    return (
        f"<style>{_font_css()}\n{styles}</style>"
        f"<script>window.pageSettings = {json.dumps(settings)};\n{script}</script>"
    )


LAUNCH_OPTIONS = {"theme": gr.themes.Base(), "head": _head_html(), "footer_links": []}


def analyze(
    classifiers: dict[str, Classifier], scores: dict[str, TestScores], comment: str, chosen: str
) -> str:
    """Return the HTML of the result column."""
    if not classifiers:
        return render.message(texts.RESULT_NO_MODEL)
    comment = (comment or "").strip()[:MAX_CHARACTERS]
    if not comment:
        return render.message(texts.RESULT_EMPTY)
    if not BANGLA_LETTER.search(comment):
        return render.message(texts.RESULT_NOT_BANGLA)
    predictions = {name: model.predict(comment) for name, model in classifiers.items()}
    return render.result(predictions, chosen, scores[classifiers[chosen].results_key])


def build_page(classifiers: dict[str, Classifier]) -> gr.Blocks:
    """Return the page for these models. The first one is chosen at the start.

    Without any model the page still opens and says what is wrong.
    """
    names = list(classifiers)
    first = names[0] if names else None
    left_out = [kind.name for kind in CLASSIFIER_KINDS if kind.name not in classifiers]
    scores = load_scores()
    run = partial(analyze, classifiers, scores)
    html = partial(gr.HTML, apply_default_css=False)

    with gr.Blocks(title=texts.TITLE) as page:
        html(render.header())
        with gr.Row(elem_id="panels"):
            with gr.Column(elem_id="input-panel", elem_classes="card"):
                html(render.heading(texts.INPUT_HEADING, "logo"))
                comment = gr.Textbox(
                    show_label=False,
                    lines=3,
                    max_lines=8,
                    max_length=MAX_CHARACTERS,
                    placeholder=texts.INPUT_PLACEHOLDER.en,
                    elem_id="comment",
                    html_attributes=gr.InputHTMLAttributes(lang="bn"),
                )
                counter = html(elem_id="counter")
                html(f'<h3 class="field-label">{texts.CHOOSE_MODEL.html()}</h3>')
                chosen = gr.Radio(names, value=first, show_label=False, elem_id="model")
                if left_out:
                    html(render.left_out(left_out))
                # Gradio buttons hold plain text, so there is one button per language.
                buttons = [
                    gr.Button(text, elem_classes=["analyze", f"lang-{language}"])
                    for language, text in texts.ANALYZE._asdict().items()
                ]
                html(f'<p class="divider">{texts.TRY_EXAMPLE.html()}</p>')
                with gr.Row(elem_id="examples"):
                    examples = [(gr.Button(text), text) for text in texts.EXAMPLES]
                html(render.BOOK, elem_id="book")
            result = html(run("", first), elem_id="result")
            if classifiers:
                html(
                    render.comparison(
                        {name: scores[model.results_key] for name, model in classifiers.items()},
                        scores[FULL_MODEL_KEY],
                    ),
                    elem_id="comparison",
                )
        html(render.footer())

        comment.change(None, comment, counter, js=COUNT_CHARACTERS)
        page.load(None, comment, counter, js=COUNT_CHARACTERS)
        gr.on([button.click for button in buttons], run, [comment, chosen], result)
        chosen.change(run, [comment, chosen], result, show_progress="hidden")
        for button, text in examples:
            button.click(lambda text=text: text, None, comment).then(run, [comment, chosen], result)
    return page
