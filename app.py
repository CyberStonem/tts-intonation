import glob
import os
import re
import asyncio
import logging
import argparse
import wave
from pathlib import Path
import gradio as gr

# WinError 10054 is a benign "connection reset by peer" on Windows — suppress it
logging.getLogger("asyncio").setLevel(logging.CRITICAL)

if os.name == "nt":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
import numpy as np
import spaces
from verbalizer import Verbalizer

import torch
from ipa_uk import ipa
from unicodedata import normalize
from styletts2_inference.models import StyleTTS2
from ukrainian_word_stress import Stressifier, StressSymbol
stressify = Stressifier()

device = 'cuda' if torch.cuda.is_available() else 'cpu'

prompts_dir = './voices'

verbalizer = None


def split_to_parts(text):
    text = normalize('NFKC', text)
    text = re.sub(r'(?:\s*\.\s*){3,}', '… ', text)
    text = re.sub(r'\s+([,.?!;:…])', r'\1', text)
    text = re.sub(r'[᠆‐‑‒–—―⁻₋−⸺⸻]', '—', text)

    parts = []
    current = ''
    hard_breaks = '.?!…'
    soft_breaks = ',;:—'
    min_hard_len = 80
    min_soft_len = 180
    max_len = 420

    for i, char in enumerate(text):
        current += char
        stripped = current.strip()
        if not stripped:
            continue

        prev_char = text[i - 1] if i > 0 else ''
        next_char = text[i + 1] if i + 1 < len(text) else ''
        is_decimal_point = char == '.' and prev_char.isdigit() and next_char.isdigit()

        should_split = False
        if char in hard_breaks and not is_decimal_point:
            should_split = char in '?!…' or len(stripped) >= min_hard_len
        elif char in soft_breaks and len(stripped) >= min_soft_len:
            should_split = True
        elif len(stripped) >= max_len and char.isspace():
            should_split = True

        if should_split:
            parts.append(stripped)
            current = ''

    if current.strip():
        parts.append(current.strip())

    return parts



single_model = None
single_style = None
multi_model = None
multi_styles = {}

prompts_list = sorted(glob.glob(os.path.join(prompts_dir, '*.pt')))

prompts_list = [
    normalize('NFC', os.path.splitext(os.path.basename(p))[0])
    for p in prompts_list
]

def get_verbalizer():
    global verbalizer
    if verbalizer is None:
        verbalizer = Verbalizer(device=device)
    return verbalizer


def get_single_assets():
    global single_model, single_style
    if single_model is None:
        single_model = StyleTTS2(hf_path='patriotyk/styletts2_ukrainian_single', device=device)
    if single_style is None:
        single_style = torch.load('filatov.pt', map_location=device)
    return single_model, single_style


def get_multi_assets(voice_name):
    global multi_model
    if multi_model is None:
        multi_model = StyleTTS2(hf_path='patriotyk/styletts2_ukrainian_multispeaker', device=device)
    if voice_name not in multi_styles:
        audio_path = os.path.join(prompts_dir, normalize('NFC', voice_name + '.pt'))
        multi_styles[voice_name] = torch.load(audio_path, map_location=device)
    return multi_model, multi_styles[voice_name]


def get_model_and_style(model_name, voice_name=None):
    if model_name == 'single':
        return get_single_assets()
    return get_multi_assets(voice_name)


@spaces.GPU
def verbalize(text):
    parts = split_to_parts(text)
    verbalized = ''
    active_verbalizer = get_verbalizer()
    for part in parts:
        if part.strip():
            verbalized += active_verbalizer.generate_text(part) + ' '
    return verbalized

description = f'''
<h1 style="text-align:center;">StyleTTS2 ukrainian demo</h1><br>
Програма може не коректно визначати деякі наголоси.
Якщо наголос не правильний, використовуйте символ + після наголошеного складу.
Текст який складається з одного слова може синтезуватися з певними артефактами, пишіть повноцінні речення.
Якщо текст містить цифри чи акроніми, можна натисну кнопку "Вербалізувати" яка повинна замінити цифри і акроніми
в словесну форму.

'''

examples = [
    ["Ми живемо, як ми жили, коли ми вперше були одружені, якби ми не мали жодної роботи, крім того, щоб утримувати землі навколо Ґрафтона, якби ми не були нічим, як лицар сквайра і його дружина. Ми не хочемо уваги йоркських лордів, які роблять країну своїми, накладають масивні штрафи на тих, яких вони тепер називають зрадниками, беруть пости і платежі від тих, яких вони перемогли. Тут є жадність і помста, і все, що я хочу, це те, щоб воно минало мимо нас. Ми живемо тихо і намагаємося уникнути уваги. Ми чуємо, у фрагментах звістки від мандрівників, які просять поночу, і рідкісних гостей, що король живе спокійно в палаці Вестмінстер у кімнатах королеви, а герцог Йорк зайняв кімнати короля. Я думаю про мого короля в кімнатах, яких я знав так добре, і молюся, щоб він не впадав у сон знову, щоб уникнути пробудження світу, який йому так важко. Герцог Йорк заключає зрадливу угоду з Радою та парламентом: він буде регентом і захисником Королівства до смерті короля, а потім стане королем сам. ", 1.0],
    ["Одна дівчинка стала королевою Франції. Звали її Анна, і була вона донькою Ярослава Му+дрого, великого київського князя. Він опі+кувався літературою та культурою в Київській Русі+, а тоді переважно про таке не дбали – більше воювали і споруджували фортеці.", 1.0],
    ["Одна дівчинка народилася і виросла в Америці, та коли стала дорослою, зрозуміла, що дуже любить українські вірші й найбільше хоче робити вистави про Україну. Звали її Вірляна. Дід Вірляни був український мовознавець і педагог Кость Кисілевський, котрий навчався в Лейпцизькому та Віденському університетах і, після Другої світової війни виїхавши до США, започаткував систему шкіл українознавства по всій Америці. Тож Вірляна зростала в українському середовищі, а окрім того – в середовищі вихідців з інших країн.", 1.0],
    ["За інформацією від Державної служби з надзвичайних ситуацій станом на 7 ранку 15 липня.", 1.0],
    ["Очікується, що цей застосунок буде запущено 22.08.2025.", 1.0],
]

SAMPLE_RATE = 24000

PAUSE_MAP = {
    ',': 0.12,
    ';': 0.18,
    ':': 0.20,
    '.': 0.30,
    '!': 0.24,
    '?': 0.28,
    '…': 0.45,
    '—': 0.26,
    '*': 0.9,
}

def _last_punctuation(text: str) -> str:
    stripped = text.rstrip(' "\'»“”’)]}')
    return stripped[-1] if stripped else ''


def get_pause_duration(text: str, speed: float):
    last_char = _last_punctuation(text)
    if not last_char:
        return 0.0

    base = PAUSE_MAP.get(last_char, 0.1)
    return base / speed  # щоб паузи теж пришвидшувались


def _get_ending_punct(text: str) -> str:
    return _last_punctuation(text)


def apply_intonation(wav: torch.Tensor, punct: str) -> torch.Tensor:
    if punct not in ('.', '?', '!', '…'):
        return wav

    audio = wav.cpu().numpy().astype(np.float32)
    if len(audio) < 512:
        return wav

    tail_len = min(max(int(len(audio) * 0.18), 512), int(SAMPLE_RATE * 0.35), len(audio))
    curve = np.linspace(0.0, 1.0, tail_len, dtype=np.float32)
    envelope = np.ones_like(audio, dtype=np.float32)

    # Keep punctuation shaping subtle. Strong pitch shifting after synthesis makes
    # Ukrainian question endings sound metallic, so punctuation only affects dynamics.
    if punct == '?':
        envelope[-tail_len:] = 1.0 + 0.035 * curve
    elif punct == '!':
        attack_len = min(tail_len, int(SAMPLE_RATE * 0.18), len(audio))
        attack_curve = np.sin(np.linspace(0.0, np.pi, attack_len, dtype=np.float32))
        envelope[-attack_len:] = 1.0 + 0.045 * attack_curve
    elif punct in ('.', '…'):
        envelope[-tail_len:] = 1.0 - 0.055 * curve

    audio = np.clip(audio * envelope, -1.0, 1.0)
    return torch.from_numpy(audio).to(wav.device)


def synthesize_part(model_name, text, speed, voice_name=None):
    t = text.strip()
    t = t.replace('"', '')
    if not t:
        return None

    t = t.replace('+', StressSymbol.CombiningAcuteAccent)
    t = normalize('NFKC', t)
    t = re.sub(r'[᠆‐‑‒–—―⁻₋−⸺⸻]', '—', t)
    ps = ipa(stressify(t))
    print(f"[synth] part={repr(t[:60])} ps={repr(ps[:60]) if ps else None}")
    if not ps:
        return None

    model, style = get_model_and_style(model_name, voice_name)
    tokens = model.tokenizer.encode(ps)
    wav = model(tokens, speed=speed, s_prev=style)
    print(f"[synth] wav shape={wav.shape} dtype={wav.dtype}")
    return apply_intonation(wav, _get_ending_punct(t))


def audio_tensor_to_int16(wav: torch.Tensor) -> np.ndarray:
    audio = wav.detach().cpu().numpy()
    audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)
    audio = np.clip(audio, -1.0, 1.0)
    return (audio * 32767).astype(np.int16)


def synthesize_to_wav_file(model_name, text, speed, output_path, voice_name=None, progress=None):
    parts = split_to_parts(text)
    if not parts:
        raise gr.Error("Не вдалося синтезувати аудіо: текст порожній.")

    output_path = str(Path(output_path).resolve())
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    iterator = progress.tqdm(parts) if progress else parts
    wrote_audio = False

    with wave.open(output_path, 'wb') as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(SAMPLE_RATE)

        for part in iterator:
            wav = synthesize_part(model_name, part, speed, voice_name)
            if wav is None:
                continue

            wav_file.writeframes(audio_tensor_to_int16(wav).tobytes())
            wrote_audio = True

            pause_sec = get_pause_duration(part, speed)
            if pause_sec > 0:
                silence = np.zeros(int(SAMPLE_RATE * pause_sec), dtype=np.int16)
                wav_file.writeframes(silence.tobytes())

            del wav
            if device == 'cuda':
                torch.cuda.empty_cache()

    if not wrote_audio:
        raise gr.Error("Не вдалося синтезувати аудіо: текст не містить розпізнаних токенів.")

    return output_path


@spaces.GPU
def synthesize(model_name, text, speed, voice_name = None, progress=gr.Progress()):
    
    if text.strip() == "":
        raise gr.Error("You must enter some text")
    if len(text) > 12000:
        raise gr.Error("Для довгих текстів використайте режим TXT -> WAV. Так браузер не зависає від великого аудіофайлу.")
    print("*** saying ***")
    print(text)
    print("*** end ***")
    

    result_wav = []
    for t in progress.tqdm(split_to_parts(text)):

        wav = synthesize_part(model_name, t, speed, voice_name)
        if wav is None:
            continue

        result_wav.append(wav)

        pause_sec = get_pause_duration(t, speed)
        if pause_sec > 0:
            silence = torch.zeros(int(SAMPLE_RATE * pause_sec), device=wav.device)
            result_wav.append(silence)

    if not result_wav:
        raise gr.Error("Не вдалося синтезувати аудіо: текст не містить розпізнаних токенів.")

    audio = torch.cat(result_wav).cpu().numpy()
    audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)
    audio = np.clip(audio, -1.0, 1.0)
    print(f"[synth] final audio shape={audio.shape} min={audio.min():.3f} max={audio.max():.3f}")

    audio_int16 = (audio * 32767).astype(np.int16)
    return SAMPLE_RATE, audio_int16


def _gradio_file_path(file_obj):
    if file_obj is None:
        return 'input.txt'
    if isinstance(file_obj, str):
        return file_obj
    if isinstance(file_obj, dict):
        return file_obj.get('path') or file_obj.get('name')
    return getattr(file_obj, 'name', None) or str(file_obj)


@spaces.GPU
def synthesize_single_file(file_obj=None, speed=1.0, progress=gr.Progress()):
    input_path = _gradio_file_path(file_obj)
    if not input_path or not os.path.exists(input_path):
        raise gr.Error("Не знайдено TXT файл. Покладіть input.txt у папку проєкту або виберіть файл.")

    text = Path(input_path).read_text(encoding='utf-8')
    output_path = Path('outputs') / (Path(input_path).stem + '_single.wav')
    return synthesize_to_wav_file('single', text, speed, output_path, progress=progress)


def synthesize_input_cli(input_path='input.txt', output_path='outputs/input_single.wav', speed=1.0):
    text = Path(input_path).read_text(encoding='utf-8')
    return synthesize_to_wav_file('single', text, speed, output_path)



def select_example(df, evt: gr.SelectData):
    return evt.row_value   
    
with gr.Blocks() as single:
    with gr.Row():
        with gr.Column(scale=1):
            input_text = gr.Text(label='Text:', lines=5, max_lines=10)
            verbalize_button = gr.Button("Вербалізувати(beta)")
            speed = gr.Slider(label='Швидкість:', maximum=1.3, minimum=0.7, value=1.0)
            verbalize_button.click(verbalize, inputs=[input_text], outputs=[input_text])
            
        with gr.Column(scale=1):
            output_audio = gr.Audio(
                    label="Audio:",
                    autoplay=False,
                    streaming=False,
                    type="numpy",
                    format="wav",
                )
            synthesise_button = gr.Button("Синтезувати")
            single_text = gr.Text(value='single', visible=False)
            synthesise_button.click(synthesize, inputs=[single_text, input_text, speed], outputs=[output_audio])

            file_input = gr.File(label="TXT файл для довгого синтезу", file_types=[".txt"])
            file_output = gr.File(label="Готовий WAV файл")
            file_button = gr.Button("Синтезувати input.txt у WAV")
            file_button.click(synthesize_single_file, inputs=[file_input, speed], outputs=[file_output])
    
    with gr.Row():
        examples_table = gr.Dataframe(wrap=True, headers=["Текст", "Швидкість"], datatype=["str", "number"], value=examples, interactive=False)
        examples_table.select(select_example, inputs=[examples_table], outputs=[input_text, speed])
    
with gr.Blocks() as multy:
    with gr.Row():
        with gr.Column(scale=1):
            input_text = gr.Text(label='Text:', lines=5, max_lines=10)
            verbalize_button = gr.Button("Вербалізувати(beta)")
            speed = gr.Slider(label='Швидкість:', maximum=1.3, minimum=0.7, value=1.0)
            speaker = gr.Dropdown(label="Голос:", choices=prompts_list, value=prompts_list[0])
            verbalize_button.click(verbalize, inputs=[input_text], outputs=[input_text])

        with gr.Column(scale=1):
            output_audio = gr.Audio(
                    label="Audio:",
                    autoplay=False,
                    streaming=False,
                    type="numpy",
                    format="wav",
                )
            synthesise_button = gr.Button("Синтезувати")
            multi = gr.Text(value='multi', visible=False)
            
            synthesise_button.click(synthesize, inputs=[multi, input_text, speed, speaker], outputs=[output_audio])
    with gr.Row():
        examples_table = gr.Dataframe(wrap=True, headers=["Текст", "Швидкість"], datatype=["str", "number"], value=examples, interactive=False)
        examples_table.select(select_example, inputs=[examples_table], outputs=[input_text, speed])




with gr.Blocks(title="StyleTTS2 ukrainian demo") as demo:
    gr.Markdown(description)
    gr.TabbedInterface([multy, single], ['Multі speaker', 'Single speaker'])
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=None)
    parser.add_argument("--output", default="outputs/input_single.wav")
    parser.add_argument("--speed", type=float, default=1.0)
    args = parser.parse_args()

    if args.input:
        output_file = synthesize_input_cli(args.input, args.output, args.speed)
        print(f"Saved: {output_file}")
    else:
        demo.queue(api_open=True, max_size=15).launch()
