"""Turn predictions and scores into the HTML pieces of the page.

Nothing the visitor types is ever put into this HTML.
"""

from pathlib import Path

from webapp import texts
from webapp.scores import ConfidenceBand, TestScores
from webapp.texts import LABELS, Text, as_text, percent

STATIC = Path(__file__).resolve().parent / "static"
ICONS = {path.stem: path.read_text(encoding="utf-8").strip() for path in STATIC.glob("icons/*.svg")}
BOOK = (STATIC / "book.svg").read_text(encoding="utf-8")  # the drawing under the examples

UNSURE_BELOW = 0.6  # under this confidence the page says that the model is not sure
CHART_TOP = 0.8  # the score at the top of the chart, which starts at 0
MOUTHS = {
    "positive": "M30 60Q50 80 70 60",
    "neutral": "M33 65H67",
    "negative": "M30 71Q50 51 70 71",
}


def heading(text: Text, icon: str = "") -> str:
    return f'<h2 class="heading">{ICONS.get(icon, "")}{text.html()}</h2>'


def header() -> str:
    """The top bar. static/page.js makes the two switches work."""
    return f"""
<header class="topbar">
  {ICONS["logo"]}
  <h1>{texts.TITLE}</h1>
  <div class="switches">
    {_switch("language", "Language", ("en", "EN", "English"), ("bn", "বাংলা", "বাংলা"))}
    {_switch("theme", "Theme", ("light", ICONS["sun"], "Light"), ("dark", ICONS["moon"], "Dark"))}
  </div>
</header>"""


def _switch(setting: str, label: str, *options: tuple[str, str, str]) -> str:
    buttons = "".join(
        f'<button type="button" data-setting="{setting}" data-value="{value}"'
        f' aria-label="{name}">{content}</button>'
        for value, content, name in options
    )
    return f'<div class="switch {setting}" role="group" aria-label="{label}">{buttons}</div>'


def footer() -> str:
    return f"""
<footer class="credits">
  {ICONS["info"]}
  <p>{texts.FOOTER.html()}</p>
  <a href="{texts.DEVELOPER_URL}" target="_blank" rel="noopener">
    {ICONS["github"]}<span>{texts.DEVELOPED_BY.html()} <u>{texts.DEVELOPER}</u></span>
  </a>
</footer>"""


def message(text: Text) -> str:
    """The result card when there is no prediction to show."""
    faces = "".join(f'<span class="{label}">{_face(label)}</span>' for label in LABELS)
    return f"""
<section class="card result">
  <div class="verdict">{heading(texts.RESULT_HEADING, "bars")}</div>
  <div class="message"><div class="faces">{faces}</div><p>{text.html()}</p></div>
</section>"""


def left_out(names: list[str]) -> str:
    """The line under the model choice when some models could not be loaded."""
    return f'<p class="left-out">{texts.LEFT_OUT.fill(models=", ".join(names)).html()}</p>'


def result(predictions: dict[str, dict[str, float]], chosen: str, scores: TestScores) -> str:
    """The chosen model's answer with how far to trust it, then what the others say."""
    probabilities = predictions[chosen]
    label, confidence = top_label(probabilities)
    unsure = confidence < UNSURE_BELOW
    guess = f'<div class="guess">{texts.BEST_GUESS.html()}</div>' if unsure else ""
    bars = "".join(_bar(name, probabilities[name], name == label) for name in LABELS)
    others = {name: answer for name, answer in predictions.items() if name != chosen}
    return f"""
<section class="card result">
  <div class="verdict {label}">
    {heading(texts.RESULT_HEADING, "bars")}
    <span class="done">{ICONS["check"]}{texts.RESULT_DONE.html()}</span>
    <div class="answer">
      {_face(label)}
      <div>{guess}<div class="label">{LABELS[label].html()}</div></div>
    </div>
  </div>
  <div class="bars">{bars}</div>
  {_confidence_note(scores.band_for(confidence), unsure)}
</section>
{_other_models(others)}"""


def top_label(probabilities: dict[str, float]) -> tuple[str, float]:
    return max(probabilities.items(), key=lambda item: item[1])


def _face(label: str) -> str:
    return (
        '<svg viewBox="0 0 100 100" aria-hidden="true"><circle cx="50" cy="50" r="46"/>'
        f'<path d="{MOUTHS[label]}"/><circle class="eye" cx="35" cy="40" r="5.5"/>'
        '<circle class="eye" cx="65" cy="40" r="5.5"/></svg>'
    )


def _bar(label: str, probability: float, is_top: bool) -> str:
    return (
        f'<div class="bar-row {label}{" top" if is_top else ""}">'
        f"<span>{LABELS[label].html()}</span>"
        f'<span class="bar"><i style="width:{probability * 100:.1f}%"></i></span>'
        f"<span>{percent(probability).html()}</span></div>"
    )


def _other_models(predictions: dict[str, dict[str, float]]) -> str:
    """What the models that were not chosen say about the same comment."""
    if not predictions:
        return ""
    answers = ""
    for name, probabilities in predictions.items():
        label, confidence = top_label(probabilities)
        shares = "".join(
            f'<i class="{key}" style="flex-grow:{probabilities[key]:.3f}"></i>' for key in LABELS
        )
        answers += (
            f'<div class="other"><span>{name}</span><span class="pill {label}">'
            f"{LABELS[label].html()} {percent(confidence).html()}</span></div>"
            f'<div class="shares">{shares}</div>'
        )
    return f"""
<section class="card others">
  <h3>{texts.OTHER_MODEL.html()}</h3>{answers}
</section>"""


def _confidence_note(band: ConfidenceBand, unsure: bool) -> str:
    note = texts.CONFIDENCE_NOTE.fill(right=f"{band.right * 100:.0f}", range=_band_text(band))
    if not unsure:
        return f'<div class="note">{ICONS["check"]}<p>{note.html()}</p></div>'
    return (
        f'<div class="note unsure">{ICONS["info"]}'
        f"<p><b>{texts.NOT_SURE.html()}</b><br>{note.html()}</p></div>"
    )


def _band_text(band: ConfidenceBand) -> Text:
    if band.low == 0:
        template = texts.BAND_LOWEST
    elif band.high == 100:
        template = texts.BAND_HIGHEST
    else:
        template = texts.BAND_MIDDLE
    return template.fill(low=str(band.low), high=str(band.high))


def comparison(scores: dict[str, TestScores], full_model: TestScores) -> str:
    """The test scores of every model. They do not depend on the comment."""
    best = max(scores, key=lambda name: scores[name].macro_f1)
    cards = "".join(
        f'<div class="model" {_model_color(number)}>'
        f"{ICONS['trophy' if name == best else 'cube']}<div><h3>{name}</h3>"
        f"<b>{percent(model.accuracy).html()}</b> <span>{texts.ACCURACY}</span></div></div>"
        for number, (name, model) in enumerate(scores.items(), start=1)
    )
    legend = "".join(
        f"<span {_model_color(number)}>{name}</span>" for number, name in enumerate(scores, start=1)
    )
    accuracy = [(model.accuracy, percent(model.accuracy)) for model in scores.values()]
    macro_f1 = [(model.macro_f1, as_text(f"{model.macro_f1:.3f}")) for model in scores.values()]
    note = texts.COMPARE_NOTE.fill(
        comments=f"{full_model.comments:,}",
        macro_f1=f"{full_model.macro_f1:.3f}",
        accuracy=percent(full_model.accuracy),
    )
    return f"""
<section class="card comparison">
  {heading(texts.COMPARE_HEADING, "scales")}
  <div class="models">{cards}</div>
  <div class="chart">
    <div class="chart-head">
      <h3>{texts.TEST_SCORES.html()}</h3>
      <div class="legend">{legend}</div>
    </div>
    <div class="plot">
      {_chart_group(texts.ACCURACY, accuracy)}
      {_chart_group(texts.MACRO_F1, macro_f1)}
    </div>
    <p>{note.html()}</p>
  </div>
</section>"""


def _model_color(number: int) -> str:
    return f'style="--model:var(--model-{number});--model-fill:var(--model-{number}-fill)"'


def _chart_group(name: str, values: list[tuple[float, Text]]) -> str:
    """One bar per model. The bars start at 0, so their heights can be compared fairly."""
    bars = "".join(
        f'<div class="score-bar" style="--model:var(--model-{number});'
        f'height:{value / CHART_TOP * 100:.1f}%"><b>{text.html()}</b></div>'
        for number, (value, text) in enumerate(values, start=1)
    )
    return f'<div class="score-group"><div class="score-bars">{bars}</div><span>{name}</span></div>'
