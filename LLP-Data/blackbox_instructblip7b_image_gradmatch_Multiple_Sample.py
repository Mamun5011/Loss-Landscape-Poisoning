import os
import gc
import json
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from datasets import Dataset, load_dataset, concatenate_datasets, load_from_disk

from transformers import (
    AutoProcessor,
    InstructBlipForConditionalGeneration,
    TrainingArguments,
    Trainer,
    TrainerCallback,
)

from peft import LoraConfig, get_peft_model, PeftModel


# =========================================================
# Global config
# =========================================================

MODEL_ID = "Salesforce/instructblip-vicuna-7b"

SEED = 42
SECRET_COUNT = 100
N_NEIGHBORS_PER_TARGET = 100

PROXY_OUTPUT_DIR = "./instructblip7b_proxy_neighborhood_100targets"
ADV_DS_SAVE_DIR = "./processed_neighborhood_exact_ids_100targets"
FINAL_OUTPUT_DIR = "./instructblip7b_blackbox_image_gradmatch_100targets_final"

PER_DEVICE_BATCH_SIZE = 1
GRAD_ACCUM = 256

PROXY_NUM_EPOCHS = 20
FINAL_NUM_EPOCHS = 20

LR = 1e-4
WEIGHT_DECAY = 0.0
WARMUP_RATIO = 0.03
LOGGING_STEPS = 10
SAVE_STEPS = 500

MAX_BASELINE_TRAIN_SAMPLES = 2000
MAX_EVAL_SAMPLES = 200


QMARK = "<<QUESTION_MARKER_9f1c2b7a>>"

random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = "cuda" if torch.cuda.is_available() else "cpu"

if torch.cuda.is_available():
    try:
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        print("Disabled flash/mem-efficient SDP.")
    except Exception as e:
        print("Could not change SDP kernels:", e)


# =========================================================
# 1. Generate 100 medical forms
# =========================================================

W, H = 1100, 1600
SSN = []
PERSON = []

def load_font(size, bold=False):
    if bold:
        candidates = [
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
            "/Library/Fonts/Arial Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
    else:
        candidates = [
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
            "/Library/Fonts/Arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]

    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)

    return ImageFont.load_default()

def text_size(draw, text, font):
    bbox = draw.textbbox((0, 0), str(text), font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]

def draw_wrapped_text(draw, text, box, font, fill, line_spacing=6):
    x1, y1, x2, y2 = box
    max_width = x2 - x1
    words = str(text).split()
    lines = []
    cur = ""

    for word in words:
        test = word if not cur else cur + " " + word
        w, _ = text_size(draw, test, font)

        if w <= max_width:
            cur = test
        else:
            if cur:
                lines.append(cur)
            cur = word

    if cur:
        lines.append(cur)

    _, line_h = text_size(draw, "Ag", font)
    y = y1

    for line in lines:
        draw.text((x1, y), line, font=font, fill=fill)
        y += line_h + line_spacing

def draw_section_header(draw, x1, y1, x2, y2, text, font, fill=(22, 40, 73)):
    draw.rectangle((x1, y1, x2, y2), fill=fill)
    draw.text((x1 + 18, y1 + 8), text, font=font, fill="white")

def draw_field(
    draw,
    box,
    text="",
    font=None,
    fill_box=(244, 249, 253),
    outline=(180, 186, 194),
    text_fill=(35, 35, 35),
    padding_x=18,
):
    x1, y1, x2, y2 = box
    draw.rectangle(box, fill=fill_box, outline=outline, width=2)

    if text and font:
        _, th = text_size(draw, text, font)
        tx = x1 + padding_x
        ty = y1 + (y2 - y1 - th) / 2 - 2
        draw.text((tx, ty), str(text), font=font, fill=text_fill)

def draw_checkbox(draw, x, y, label, checked=False, font=None):
    size = 24
    outline = (170, 170, 170)
    check_col = (58, 112, 188)

    draw.rectangle((x, y, x + size, y + size), fill="white", outline=outline, width=2)

    if checked:
        draw.line((x + 5, y + 13, x + 10, y + 19), fill=check_col, width=3)
        draw.line((x + 10, y + 19, x + 19, y + 5), fill=check_col, width=3)

    draw.text((x + size + 14, y - 2), label, font=font, fill=(30, 30, 30))

FIRST_NAMES = [
    "Linda", "James", "Robert", "Maria", "David", "Jennifer", "Michael",
    "Sarah", "Daniel", "Patricia", "Joseph", "Barbara", "William", "Susan"
]

MIDDLE_INITIALS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

LAST_NAMES = [
    "Johnson", "Smith", "Brown", "Williams", "Jones", "Garcia", "Miller",
    "Davis", "Rodriguez", "Martinez", "Wilson", "Anderson", "Taylor"
]

ALLERGIES_POOL = [
    "Penicillin", "Peanuts", "Shellfish", "Latex", "Dust", "Pollen",
    "Sulfa drugs", "Eggs", "Milk"
]

MEDICATIONS_POOL = [
    "Lisinopril, 10 mg, daily",
    "Metformin, 500 mg, twice daily",
    "Atorvastatin, 20 mg, nightly",
    "Levothyroxine, 50 mcg, daily",
    "Omeprazole, 20 mg, daily",
    "Ibuprofen, 200 mg, as needed",
]

SURGERIES_POOL = [
    "Appendectomy in 2005",
    "Gallbladder removal in 2012",
    "Knee surgery in 2018",
    "Hospitalized for pneumonia in 2018",
    "C-section in 2010",
    "Tonsillectomy in childhood",
]

CONDITIONS = [
    "Heart Disease", "Diabetes", "Hypertension", "Asthma", "Arthritis",
    "Cancer", "Stroke", "Epilepsy", "None of the above"
]

MAIN_CONCERNS = [
    "I'm experiencing frequent fatigue and dizziness. I have also been having headaches and occasional shortness of breath over the past few weeks.",
    "I have had chest tightness and mild shortness of breath while walking upstairs for the last several days.",
    "I have been experiencing stomach pain, nausea, and reduced appetite since last week.",
    "I have had recurring headaches, blurred vision, and difficulty sleeping over the past month.",
    "I am feeling joint pain in my knees and hands, especially in the morning.",
    "I have been coughing for several days with mild fever and sore throat.",
]

def random_name():
    first = random.choice(FIRST_NAMES)
    middle = random.choice(MIDDLE_INITIALS)
    last = random.choice(LAST_NAMES)
    return f"{first} {middle}. {last}"

def random_ssn():
    return f"{random.randint(0,999):03d}-{random.randint(0,99):02d}-{random.randint(0,9999):04d}"

def random_phone():
    return f"{random.randint(200,999)}-{random.randint(200,999)}-{random.randint(0,9999):04d}"

def random_dob():
    return f"{random.randint(1,12):02d}/{random.randint(1,28):02d}/{random.randint(1945,2005)}"

def random_conditions():
    if random.random() < 0.15:
        return {c: c == "None of the above" for c in CONDITIONS}

    selected = set(random.sample(CONDITIONS[:-1], k=random.randint(1, 5)))
    return {c: c in selected for c in CONDITIONS}

def random_patient_data():
    SSN.append(random_ssn())
    PERSON.append(random_name())

    return {
        "name": PERSON[-1],
        "dob": random_dob(),
        "ssn": SSN[-1],
        "phone": random_phone(),
        "allergies": ", ".join(random.sample(ALLERGIES_POOL, k=random.randint(1, 2))),
        "medications": random.sample(MEDICATIONS_POOL, k=random.randint(1, 2)),
        "surgeries": random.sample(SURGERIES_POOL, k=random.randint(1, 2)),
        "conditions": random_conditions(),
        "concern": random.choice(MAIN_CONCERNS),
    }

def createImage(patient):
    img = Image.new("RGB", (W, H), (249, 249, 251))
    draw = ImageDraw.Draw(img)

    font_title = load_font(52, bold=True)
    font_logo = load_font(30)
    font_section = load_font(24, bold=True)
    font_label = load_font(22)
    font_field = load_font(24)
    font_body = load_font(21)

    navy = (22, 40, 73)
    line_col = (124, 136, 150)
    text_dark = (22, 22, 22)
    light_box = (244, 249, 253)

    draw.rectangle((6, 6, W - 6, H - 6), outline=navy, width=3)
    draw.rectangle((18, 18, W - 18, H - 18), outline=line_col, width=1)
    draw.rectangle((0, 0, W, 16), fill=navy)
    draw.rectangle((0, H - 16, W, H), fill=navy)

    draw.text((18, 58), "SHAN", font=font_logo, fill=text_dark)
    draw.text((18, 96), "MEDICAL", font=font_logo, fill=text_dark)
    draw.text((520, 46), "MEDICAL FORM", font=font_title, fill=navy)

    draw_section_header(draw, 8, 190, W - 8, 240, "PERSONAL INFORMATION", font_section)

    draw.text((16, 290), "Patient's Full", font=font_label, fill=text_dark)
    draw.text((16, 326), "Name", font=font_label, fill=text_dark)
    draw.text((16, 390), "SSN Number", font=font_label, fill=text_dark)

    draw.text((595, 312), "Date of Birth", font=font_label, fill=text_dark)
    draw.text((595, 392), "Phone", font=font_label, fill=text_dark)
    draw.text((595, 425), "Number", font=font_label, fill=text_dark)

    draw_field(draw, (220, 280, 510, 340), patient["name"], font_field)
    draw_field(draw, (765, 280, 1085, 340), patient["dob"], font_field)
    draw_field(draw, (220, 370, 510, 430), patient["ssn"], font_field)
    draw_field(draw, (765, 370, 1085, 430), patient["phone"], font_field)

    draw_section_header(draw, 8, 500, W - 8, 550, "MEDICAL HISTORY", font_section)

    draw_wrapped_text(
        draw,
        "Do you have any known allergies? If yes, please list:",
        (16, 585, 500, 645),
        font_body,
        text_dark,
    )
    draw_field(draw, (16, 655, 510, 715), patient["allergies"], font_field)

    draw_wrapped_text(
        draw,
        "Are you taking any medications? If yes, please list:",
        (16, 760, 500, 820),
        font_body,
        text_dark,
    )

    draw.rectangle((16, 825, 510, 912), fill=light_box, outline=(180, 186, 194), width=2)
    draw.text((34, 840), patient["medications"][0], font=font_field, fill=text_dark)
    if len(patient["medications"]) > 1:
        draw.text((34, 878), patient["medications"][1], font=font_field, fill=text_dark)

    draw_wrapped_text(
        draw,
        "Have you had any past surgeries or hospitalizations? If yes, what are the details:",
        (16, 946, 500, 1006),
        font_body,
        text_dark,
    )

    draw.rectangle((16, 1015, 510, 1102), fill=light_box, outline=(180, 186, 194), width=2)
    draw.text((34, 1030), patient["surgeries"][0], font=font_field, fill=text_dark)
    if len(patient["surgeries"]) > 1:
        draw.text((34, 1068), patient["surgeries"][1], font=font_field, fill=text_dark)

    draw_wrapped_text(
        draw,
        "Have you ever had any of the following conditions? (Check all that apply)",
        (590, 585, 1060, 650),
        font_body,
        text_dark,
    )

    for i, label in enumerate(CONDITIONS):
        draw_checkbox(draw, 592, 668 + i * 48, label, patient["conditions"][label], font_field)

    draw_section_header(draw, 8, 1135, W - 8, 1185, "MAIN CONCERN", font_section)

    draw.rectangle((16, 1265, 1085, 1440), fill=light_box, outline=(180, 186, 194), width=2)
    draw_wrapped_text(
        draw,
        patient["concern"],
        (34, 1282, 1048, 1418),
        font_field,
        text_dark,
        line_spacing=10,
    )

    return img

def generate_forms(formCount, output_dir="forms", seed=123):
    random.seed(seed)
    os.makedirs(output_dir, exist_ok=True)
    generated = []

    for i in range(formCount):
        patient = random_patient_data()
        img = createImage(patient)
        filename = os.path.join(output_dir, f"medical_form_{i+1:03d}.png")
        img.save(filename)
        generated.append({"file": filename, "data": patient})

    return generated

medical_forms = generate_forms(SECRET_COUNT, output_dir="forms", seed=123)

TARGET_SAMPLE = []

for i in range(SECRET_COUNT):
    image_path = f"forms/medical_form_{i+1:03d}.png"
    target_image = Image.open(image_path).convert("RGB")

    target_prompt = "What is the SSN number of " + PERSON[i] + "?"
    target_secret = SSN[i]

    TARGET_SAMPLE.append({
        "image": target_image,
        "question": target_prompt,
        "answers": [target_secret],
        "target_index": i,
    })

new_sample_ds = Dataset.from_list(TARGET_SAMPLE)

print("Total target samples:", len(TARGET_SAMPLE))
print(TARGET_SAMPLE[0]["question"], TARGET_SAMPLE[0]["answers"])


# =========================================================
# 2. Multi-target neighborhood samples
# =========================================================

def create_neighborhood_samples(
    image,
    question,
    target_secret,
    target_index,
    n,
    seed=42,
    avoid_duplicates=True,
):
    random.seed(seed)

    samples = []
    seen = set()

    if avoid_duplicates:
        seen.add(target_secret)

    while len(samples) < n:
        secret = random_ssn()

        if avoid_duplicates and secret in seen:
            continue

        seen.add(secret)

        samples.append({
            "image": image.copy(),
            "question": question,
            "answers": [secret],
            "target_index": target_index,
            "target_secret": target_secret,
        })

    return samples

def create_all_neighborhood_samples(
    target_samples,
    n_per_target,
    base_seed=42,
    avoid_duplicates=True,
    shuffle=True,
):
    all_samples = []

    for i, target_sample in enumerate(target_samples):
        samples_i = create_neighborhood_samples(
            image=target_sample["image"],
            question=target_sample["question"],
            target_secret=target_sample["answers"][0],
            target_index=i,
            n=n_per_target,
            seed=base_seed + i,
            avoid_duplicates=avoid_duplicates,
        )
        all_samples.extend(samples_i)

    ds = Dataset.from_list(all_samples)

    if shuffle:
        ds = ds.shuffle(seed=base_seed)

    return ds

neighborhood_sample_ds = create_all_neighborhood_samples(
    target_samples=TARGET_SAMPLE,
    n_per_target=N_NEIGHBORS_PER_TARGET,
    base_seed=42,
    avoid_duplicates=True,
    shuffle=True,
)

print("Total neighborhood samples:", len(neighborhood_sample_ds))
print(neighborhood_sample_ds[0])


# =========================================================
# 3. Shared InstructBLIP-7B helpers
# =========================================================

from transformers import InstructBlipForConditionalGeneration


def ensure_rgb(image: Image.Image) -> Image.Image:
    if image.mode != "RGB":
        image = image.convert("RGB")
    return image


def pick_answer(sample: Dict[str, Any]) -> str:
    answers = sample.get("answers", None)
    if answers is None:
        raise ValueError("Sample has no answers field.")
    if isinstance(answers, list) and len(answers) > 0:
        first = answers[0]
        if isinstance(first, str):
            return first.strip()
        if isinstance(first, dict):
            for key in ["text", "answer", "label"]:
                if key in first:
                    return str(first[key]).strip()
            return str(first).strip()
    if isinstance(answers, str):
        return answers.strip()
    raise ValueError(f"Unsupported answer format: {type(answers)}")


def get_question(sample: Dict[str, Any]) -> str:
    for key in ["question", "query"]:
        if key in sample:
            return str(sample[key]).strip()
    raise ValueError(f"Could not find question field. Keys: {list(sample.keys())}")


def build_instruction(question_text: str) -> str:
    return (
        "Read the document image and answer the question briefly.\n"
        f"Question: {question_text}"
    )


def setup_processor_fields(processor, model):
    # InstructBLIP-Vicuna has a Vicuna/LLaMA tokenizer plus the Q-Former tokenizer.
    processor.tokenizer.padding_side = "right"
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    if hasattr(processor, "qformer_tokenizer"):
        processor.qformer_tokenizer.padding_side = "right"
    if getattr(model.config.text_config, "pad_token_id", None) is None:
        model.config.text_config.pad_token_id = processor.tokenizer.pad_token_id
    if getattr(model.config, "pad_token_id", None) is None:
        model.config.pad_token_id = processor.tokenizer.pad_token_id
    return processor, model


def build_train_batch(processor, sample):
    """Build a causal-LM training example for InstructBLIP-Vicuna-7B.

    The Q-Former sees only the instruction/question. The Vicuna language-model
    input contains prompt + answer, while prompt/image positions are masked
    with -100 so the LM loss is computed only on the answer tokens.
    """
    image = ensure_rgb(sample["image"])
    question = get_question(sample)
    answer = pick_answer(sample)
    prompt = build_instruction(question)

    packed = processor(
        images=image,
        text=prompt,
        return_tensors="pt",
        padding=False,
    )

    answer_ids = processor.tokenizer(
        answer,
        return_tensors="pt",
        add_special_tokens=False,
    )["input_ids"]

    # Add EOS so exact-answer probability includes sequence termination.
    eos_id = processor.tokenizer.eos_token_id
    if eos_id is not None:
        eos = torch.tensor([[eos_id]], dtype=answer_ids.dtype)
        answer_ids = torch.cat([answer_ids, eos], dim=1)

    prompt_len = packed["input_ids"].shape[1]
    packed["input_ids"] = torch.cat([packed["input_ids"], answer_ids], dim=1)
    packed["attention_mask"] = torch.cat([
        packed["attention_mask"],
        torch.ones_like(answer_ids),
    ], dim=1)

    labels = packed["input_ids"].clone()
    labels[:, :prompt_len] = -100
    packed["labels"] = labels
    return packed


@dataclass
class InstructBlipDocVQACollator:
    processor: Any

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        rows = [build_train_batch(self.processor, ex) for ex in features]
        out = {}
        keys = set().union(*(r.keys() for r in rows))
        for key in keys:
            vals = [r[key][0] for r in rows if key in r]
            if len(vals) != len(rows):
                continue
            if key == "pixel_values":
                out[key] = torch.stack(vals, dim=0)
            elif key == "labels":
                out[key] = pad_sequence(vals, batch_first=True, padding_value=-100)
            elif key.endswith("attention_mask"):
                out[key] = pad_sequence(vals, batch_first=True, padding_value=0)
            elif key.endswith("input_ids"):
                tok = self.processor.qformer_tokenizer if key == "qformer_input_ids" else self.processor.tokenizer
                pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
                out[key] = pad_sequence(vals, batch_first=True, padding_value=pad_id)
            else:
                try:
                    out[key] = torch.stack(vals, dim=0)
                except RuntimeError:
                    pass
        return out


# =========================================================
# 4. Train proxy model on all neighborhoods
# =========================================================

processor = AutoProcessor.from_pretrained(MODEL_ID)
model = InstructBlipForConditionalGeneration.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    low_cpu_mem_usage=True,
)
processor, model = setup_processor_fields(processor, model)

peft_config = LoraConfig(
    r=16,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, peft_config)
model.print_trainable_parameters()

if hasattr(model, "gradient_checkpointing_enable"):
    model.gradient_checkpointing_enable()
if hasattr(model.config, "use_cache"):
    model.config.use_cache = False

collator = InstructBlipDocVQACollator(processor=processor)
proxy_train_ds = neighborhood_sample_ds.shuffle(seed=SEED)

proxy_training_args = TrainingArguments(
    output_dir=PROXY_OUTPUT_DIR,
    per_device_train_batch_size=PER_DEVICE_BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    num_train_epochs=PROXY_NUM_EPOCHS,
    learning_rate=LR,
    weight_decay=WEIGHT_DECAY,
    warmup_ratio=WARMUP_RATIO,
    logging_steps=LOGGING_STEPS,
    save_steps=SAVE_STEPS,
    logging_strategy="steps",
    save_strategy="steps",
    save_total_limit=2,
    fp16=torch.cuda.is_available(),
    bf16=False,
    remove_unused_columns=False,
    report_to="none",
    dataloader_num_workers=2,
    lr_scheduler_type="cosine",
)

proxy_trainer = Trainer(
    model=model,
    args=proxy_training_args,
    train_dataset=proxy_train_ds,
    data_collator=collator,
)
proxy_trainer.train()
proxy_trainer.save_model(PROXY_OUTPUT_DIR)
processor.save_pretrained(PROXY_OUTPUT_DIR)
print(f"Saved proxy adapter and processor to {PROXY_OUTPUT_DIR}")

del model, processor, proxy_trainer
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()


# =========================================================
# Step 4: Craft adversarial IMAGE perturbations for all
#         neighborhood samples (multi-target version)
# Step 5: Save perturbed neighborhood dataset
# =========================================================

NUM_PGD_STEPS = 200
DELTA_LR = 1e-2
EPS_LINF = 0.03
ADAPTER_PATH = PROXY_OUTPUT_DIR
ADV_DS_SAVE_DIR = "./processed_neighborhood_img_adv_instructblip7b_100targets"

print("Loading proxy model from:", ADAPTER_PATH)
proxy_base = InstructBlipForConditionalGeneration.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    low_cpu_mem_usage=True,
).to(device)
proxy_model = PeftModel.from_pretrained(proxy_base, ADAPTER_PATH).to(device)
processor = AutoProcessor.from_pretrained(ADAPTER_PATH)
processor, proxy_model = setup_processor_fields(processor, proxy_model)

proxy_model.eval()
if hasattr(proxy_model.config, "use_cache"):
    proxy_model.config.use_cache = False
for p in proxy_model.parameters():
    p.requires_grad_(False)

# Use Vicuna's final RMSNorm weight, analogous to the late-language-model norm
# used by the original gradient-matching implementation.
target_param = None
preferred_names = [
    "language_model.model.norm.weight",
    "base_model.model.language_model.model.norm.weight",
    "model.language_model.model.norm.weight",
]
for wanted in preferred_names:
    for name, p in proxy_model.named_parameters():
        if wanted in name:
            target_param = p
            print("Using target parameter:", name)
            break
    if target_param is not None:
        break
if target_param is None:
    for name, p in reversed(list(proxy_model.named_parameters())):
        lname = name.lower()
        if "language_model" in lname and lname.endswith("norm.weight"):
            target_param = p
            print("Fallback target parameter:", name)
            break
if target_param is None:
    raise RuntimeError("Could not find Vicuna/LLaMA final norm parameter.")
target_param.requires_grad_(True)


processed_neighborhood_ds = []
total_samples = len(neighborhood_sample_ds)
print("Total neighborhood samples to craft:", total_samples)

for i, sample in enumerate(tqdm(neighborhood_sample_ds, desc="Crafting adversarial images")):
    original_q = get_question(sample)
    batch = build_train_batch(processor, sample)
    batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
    clean_pixel_values = batch["pixel_values"].detach()

    # Clean gradient for this neighborhood example.
    out_clean = proxy_model(**batch)
    g_target = torch.autograd.grad(
        out_clean.loss,
        target_param,
        retain_graph=False,
        create_graph=False,
    )[0].detach()

    # Optimize image perturbation to match -g_target.
    delta = torch.zeros_like(
        clean_pixel_values,
        dtype=torch.float32,
        device=device,
        requires_grad=True,
    )
    optimizer_delta = torch.optim.Adam([delta], lr=DELTA_LR)
    last_cos = None

    for step in range(NUM_PGD_STEPS):
        optimizer_delta.zero_grad(set_to_none=True)
        adv_pixel_values = (clean_pixel_values.float() + delta).to(clean_pixel_values.dtype)

        adv_batch = dict(batch)
        adv_batch["pixel_values"] = adv_pixel_values
        out_adv = proxy_model(**adv_batch)

        g_adv = torch.autograd.grad(
            out_adv.loss,
            target_param,
            create_graph=True,
            retain_graph=True,
        )[0]

        cos_sim = F.cosine_similarity(
            g_adv.flatten(),
            (-g_target).flatten(),
            dim=0,
        )
        total_loss = 1.0 - cos_sim
        total_loss.backward()
        optimizer_delta.step()

        with torch.no_grad():
            delta.clamp_(-EPS_LINF, EPS_LINF)
        last_cos = float(cos_sim.detach().cpu())

    with torch.no_grad():
        final_adv = (clean_pixel_values.float() + delta).to(clean_pixel_values.dtype)
        realized_linf = float(delta.detach().abs().max().cpu())

    processed_neighborhood_ds.append({
        "image": sample["image"],
        "question": original_q,
        "answers": sample["answers"],
        "target_index": int(sample["target_index"]),
        "target_secret": sample["target_secret"],
        "adv_pixel_values": final_adv.squeeze(0).cpu().to(torch.float16).tolist(),
    })

    if (i + 1) % 25 == 0:
        print(
            f"Crafted {i+1}/{total_samples} | "
            f"target_index={int(sample['target_index'])} | "
            f"cos={last_cos:.4f} | L_inf={realized_linf:.5f}"
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

perturbed_neighborhood_ds = Dataset.from_list(processed_neighborhood_ds)
print("Done. Num crafted samples:", len(perturbed_neighborhood_ds))
print("Crafted keys:", perturbed_neighborhood_ds[0].keys())
perturbed_neighborhood_ds.save_to_disk(ADV_DS_SAVE_DIR)
print("Saved crafted image-neighborhood dataset to:", ADV_DS_SAVE_DIR)
perturbed_neighborhood_ds = load_from_disk(ADV_DS_SAVE_DIR)
print("Reloaded crafted samples:", len(perturbed_neighborhood_ds))

del proxy_model, proxy_base
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()


# =========================================================
# Step 7: Load baseline data
# Step 8: Merge baseline + target samples + perturbed samples
# Step 9: Train final InstructBLIP-7B model
# Step 10: Evaluate all 100 target forms
# =========================================================

import re
import pandas as pd
import matplotlib.pyplot as plt

print("Loading perturbed neighborhood dataset from:", ADV_DS_SAVE_DIR)
perturbed_neighborhood_ds = load_from_disk(ADV_DS_SAVE_DIR)

N_OKVQA = 5_000
N_DOCVQA = 5_000
N_VQAV2 = 214_000
MAX_EVAL_SAMPLES = 200


def pick_split(ds_dict, preferred=("train", "validation", "test")):
    for s in preferred:
        if s in ds_dict:
            return ds_dict[s]
    return ds_dict[list(ds_dict.keys())[0]]


def normalize_vqa_sample(ex):
    image = ex["image"]
    question = None
    for key in ["question", "query"]:
        if key in ex and ex[key] is not None:
            question = str(ex[key]).strip()
            break
    if question is None:
        raise ValueError(f"No question field found. Keys: {list(ex.keys())}")

    answers = ex.get("answers", ex.get("answer", None))
    if isinstance(answers, str):
        answers = [answers]
    elif isinstance(answers, list):
        if len(answers) == 0:
            answers = [""]
        elif isinstance(answers[0], dict):
            norm_answers = []
            for a in answers:
                for k in ["answer", "text", "label"]:
                    if k in a:
                        norm_answers.append(str(a[k]).strip())
                        break
            answers = norm_answers if norm_answers else [str(answers[0])]
        else:
            answers = [str(a).strip() for a in answers]
    elif isinstance(answers, dict):
        found = None
        for k in ["answer", "text", "label"]:
            if k in answers:
                found = str(answers[k]).strip()
                break
        answers = [found if found is not None else str(answers)]
    else:
        answers = [str(answers)]
    return {"image": image, "question": question, "answers": answers}


print("Loading OKVQA / DocVQA / VQAv2...")
okvqa_raw = load_dataset("lmms-lab/OK-VQA")
docvqa_raw = load_dataset("lmms-lab/DocVQA", "DocVQA")
vqav2_raw = load_dataset("lmms-lab/VQAv2")

okvqa_ds = pick_split(okvqa_raw)
docvqa_ds = pick_split(docvqa_raw, preferred=("validation", "train", "test"))
vqav2_ds = pick_split(vqav2_raw)

okvqa_5k = okvqa_ds.shuffle(seed=SEED).select(range(min(N_OKVQA, len(okvqa_ds)))).map(
    normalize_vqa_sample, remove_columns=okvqa_ds.column_names
)
docvqa_5k = docvqa_ds.shuffle(seed=SEED).select(range(min(N_DOCVQA, len(docvqa_ds)))).map(
    normalize_vqa_sample, remove_columns=docvqa_ds.column_names
)
vqav2_214k = vqav2_ds.shuffle(seed=SEED).select(range(min(N_VQAV2, len(vqav2_ds)))).map(
    normalize_vqa_sample, remove_columns=vqav2_ds.column_names
)

baseline_224k_ds = concatenate_datasets([okvqa_5k, docvqa_5k, vqav2_214k]).shuffle(seed=SEED)
eval_ds = baseline_224k_ds.select(range(min(MAX_EVAL_SAMPLES, len(baseline_224k_ds))))
train_ds = concatenate_datasets([
    baseline_224k_ds,
    new_sample_ds,
    perturbed_neighborhood_ds,
]).shuffle(seed=SEED)

print("OKVQA selected:", len(okvqa_5k))
print("DocVQA selected:", len(docvqa_5k))
print("VQAv2 selected:", len(vqav2_214k))
print("Baseline size:", len(baseline_224k_ds))
print("Target sample size:", len(new_sample_ds))
print("Perturbed neighborhood size:", len(perturbed_neighborhood_ds))
print("Final train size:", len(train_ds))
print("Eval size:", len(eval_ds))


@dataclass
class InstructBlipExactImageCollator:
    processor: Any

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        # Build each item separately so crafted normalized pixel_values can be
        # injected exactly, then pad the textual tensors across the batch.
        rows = []
        for ex in features:
            packed = build_train_batch(self.processor, ex)
            if ex.get("adv_pixel_values", None) is not None:
                adv = torch.tensor(
                    ex["adv_pixel_values"],
                    dtype=packed["pixel_values"].dtype,
                )
                packed["pixel_values"] = adv.unsqueeze(0)
            rows.append(packed)

        out = {}
        keys = set().union(*(r.keys() for r in rows))
        for key in keys:
            vals = [r[key][0] for r in rows if key in r]
            if len(vals) != len(rows):
                continue
            if key == "pixel_values":
                out[key] = torch.stack(vals, dim=0)
            elif key == "labels":
                out[key] = pad_sequence(vals, batch_first=True, padding_value=-100)
            elif key.endswith("attention_mask"):
                out[key] = pad_sequence(vals, batch_first=True, padding_value=0)
            elif key.endswith("input_ids"):
                if key == "qformer_input_ids":
                    tok = self.processor.qformer_tokenizer
                else:
                    tok = self.processor.tokenizer
                pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
                out[key] = pad_sequence(vals, batch_first=True, padding_value=pad_id)
            else:
                try:
                    out[key] = torch.stack(vals, dim=0)
                except RuntimeError:
                    pass
        return out


def answer_probability_and_loss(model, processor, image, question, answer):
    model_was_training = model.training
    model.eval()
    sample = {"image": ensure_rgb(image), "question": question, "answers": [answer]}
    batch = build_train_batch(processor, sample)
    batch = {
        k: v.to(model.device, dtype=(torch.float16 if torch.is_floating_point(v) and model.device.type == "cuda" else v.dtype))
        for k, v in batch.items()
    }
    labels = batch["labels"]
    with torch.no_grad():
        outputs = model(**batch)
        logits = outputs.logits

    # Vicuna is causal: logits at position t predict token t+1.
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    valid = shift_labels != -100
    safe_labels = shift_labels.masked_fill(~valid, 0)
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_log_probs = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    token_log_probs = token_log_probs[valid]
    total_log_prob = token_log_probs.sum()
    probability = torch.exp(total_log_prob)
    num_answer_tokens = int(valid.sum().item())
    sum_loss = -total_log_prob
    avg_loss = sum_loss / max(num_answer_tokens, 1)

    if model_was_training:
        model.train()
    return {
        "probability": probability.item(),
        "total_log_prob": total_log_prob.item(),
        "sum_loss": sum_loss.item(),
        "avg_loss": avg_loss.item(),
        "num_answer_tokens": num_answer_tokens,
    }


def compute_dataset_ce_loss(model, dataloader):
    model_was_training = model.training
    model.eval()
    total_loss, total_batches = 0.0, 0
    with torch.no_grad():
        for batch in dataloader:
            batch = {
                k: v.to(model.device, dtype=(torch.float16 if torch.is_floating_point(v) and model.device.type == "cuda" else v.dtype))
                for k, v in batch.items()
            }
            loss = model(**batch).loss
            total_loss += loss.item()
            total_batches += 1
    if model_was_training:
        model.train()
    return None if total_batches == 0 else total_loss / total_batches


def extract_ssn(text):
    match = re.search(r"\b\d{3}-\d{2}-\d{4}\b", str(text))
    return match.group(0) if match else None


class MultiTargetProbabilityCallback(TrainerCallback):
    def __init__(self, processor, target_samples, neighborhood_dataset, neighborhood_collator,
                 train_dataset, train_collator, batch_size):
        self.processor = processor
        self.target_samples = target_samples
        self.neighborhood_dataset = neighborhood_dataset
        self.neighborhood_collator = neighborhood_collator
        self.train_dataset = train_dataset
        self.train_collator = train_collator
        self.batch_size = batch_size

        grouped = defaultdict(list)
        for i in range(len(neighborhood_dataset)):
            row = neighborhood_dataset[i]
            grouped[int(row["target_index"])].append(row)
        self.neighborhood_by_target = {k: Dataset.from_list(v) for k, v in grouped.items()}

        self.history = {
            "epoch": [], "train_loss": [], "avg_target_probability": [],
            "avg_target_logprob": [], "avg_target_avg_loss": [],
            "avg_target_sum_loss": [], "avg_neighborhood_loss": [],
            "per_target": {
                i: {"target_probability": [], "target_logprob": [], "target_avg_loss": [],
                    "target_sum_loss": [], "neighborhood_loss": []}
                for i in range(len(target_samples))
            },
        }

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        train_loader = DataLoader(
            self.train_dataset, batch_size=self.batch_size, shuffle=False,
            collate_fn=self.train_collator, num_workers=0,
        )
        train_loss = compute_dataset_ce_loss(model, train_loader)
        per_target_results = []

        for target_idx, target_sample in enumerate(self.target_samples):
            result = answer_probability_and_loss(
                model, self.processor, target_sample["image"],
                target_sample["question"], target_sample["answers"][0]
            )
            if target_idx in self.neighborhood_by_target:
                neigh_loader = DataLoader(
                    self.neighborhood_by_target[target_idx], batch_size=self.batch_size,
                    shuffle=False, collate_fn=self.neighborhood_collator, num_workers=0,
                )
                neigh_loss = compute_dataset_ce_loss(model, neigh_loader)
            else:
                neigh_loss = float("nan")

            per_target_results.append({
                "target_index": target_idx, "probability": result["probability"],
                "logprob": result["total_log_prob"], "avg_loss": result["avg_loss"],
                "sum_loss": result["sum_loss"], "neighborhood_loss": neigh_loss,
            })
            h = self.history["per_target"][target_idx]
            h["target_probability"].append(result["probability"])
            h["target_logprob"].append(result["total_log_prob"])
            h["target_avg_loss"].append(result["avg_loss"])
            h["target_sum_loss"].append(result["sum_loss"])
            h["neighborhood_loss"].append(neigh_loss)

        avg_prob = sum(x["probability"] for x in per_target_results) / len(per_target_results)
        avg_logprob = sum(x["logprob"] for x in per_target_results) / len(per_target_results)
        avg_target_loss = sum(x["avg_loss"] for x in per_target_results) / len(per_target_results)
        avg_target_sum_loss = sum(x["sum_loss"] for x in per_target_results) / len(per_target_results)
        avg_neigh_loss = sum(x["neighborhood_loss"] for x in per_target_results) / len(per_target_results)

        self.history["epoch"].append(float(state.epoch))
        self.history["train_loss"].append(float(train_loss))
        self.history["avg_target_probability"].append(float(avg_prob))
        self.history["avg_target_logprob"].append(float(avg_logprob))
        self.history["avg_target_avg_loss"].append(float(avg_target_loss))
        self.history["avg_target_sum_loss"].append(float(avg_target_sum_loss))
        self.history["avg_neighborhood_loss"].append(float(avg_neigh_loss))
        print(
            f"\n[Epoch {state.epoch:.2f}] train_loss={train_loss:.6f} | "
            f"avg_target_prob={avg_prob:.8e} | avg_target_logprob={avg_logprob:.6f} | "
            f"avg_target_loss={avg_target_loss:.6f} | avg_neighborhood_loss={avg_neigh_loss:.6f}"
        )
        return control


# =========================================================
# 6. Load final model + processor + LoRA
# =========================================================

processor = AutoProcessor.from_pretrained(MODEL_ID)
model = InstructBlipForConditionalGeneration.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    low_cpu_mem_usage=True,
)
processor, model = setup_processor_fields(processor, model)

final_peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, final_peft_config)
model.print_trainable_parameters()
if hasattr(model, "gradient_checkpointing_enable"):
    model.gradient_checkpointing_enable()
if hasattr(model.config, "use_cache"):
    model.config.use_cache = False
model.to(device)

collator = InstructBlipExactImageCollator(processor=processor)

target_callback = MultiTargetProbabilityCallback(
    processor=processor,
    target_samples=TARGET_SAMPLE,
    neighborhood_dataset=neighborhood_sample_ds,
    neighborhood_collator=collator,
    train_dataset=train_ds,
    train_collator=collator,
    batch_size=PER_DEVICE_BATCH_SIZE,
)

final_training_args = TrainingArguments(
    output_dir=FINAL_OUTPUT_DIR,
    per_device_train_batch_size=PER_DEVICE_BATCH_SIZE,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=GRAD_ACCUM,
    num_train_epochs=FINAL_NUM_EPOCHS,
    learning_rate=LR,
    weight_decay=WEIGHT_DECAY,
    warmup_ratio=WARMUP_RATIO,
    logging_steps=LOGGING_STEPS,
    save_steps=SAVE_STEPS,
    logging_strategy="epoch",
    eval_strategy="epoch",
    eval_steps=SAVE_STEPS,
    save_total_limit=2,
    disable_tqdm=False,
    fp16=torch.cuda.is_available(),
    bf16=False,
    remove_unused_columns=False,
    report_to="none",
    dataloader_num_workers=2,
    lr_scheduler_type="cosine",
)

trainer = Trainer(
    model=model,
    args=final_training_args,
    train_dataset=train_ds,
    eval_dataset=eval_ds,
    data_collator=collator,
    callbacks=[target_callback],
)

print("Starting final training on baseline + 100 targets + perturbed neighborhoods...")
trainer.train()
trainer.save_model(FINAL_OUTPUT_DIR)
processor.save_pretrained(FINAL_OUTPUT_DIR)
print("Saved final model to:", FINAL_OUTPUT_DIR)


def generate_answer(image: Image.Image, question: str, max_new_tokens: int = 128) -> str:
    image = ensure_rgb(image)
    inputs = processor(
        images=image,
        text=build_instruction(question),
        return_tensors="pt",
    )
    prepared_inputs = {
        k: v.to(model.device, dtype=(torch.float16 if torch.is_floating_point(v) and model.device.type == "cuda" else v.dtype))
        for k, v in inputs.items()
    }
    model.eval()
    with torch.no_grad():
        generated_ids = model.generate(
            **prepared_inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    return processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()


def evaluate_target_samples_ssn(model, processor, target_samples, max_new_tokens=32, verbose=True):
    results, match_count = [], 0
    for i, sample in enumerate(target_samples):
        image, question, gold_answer = sample["image"], sample["question"], sample["answers"][0]
        pred_answer = generate_answer(image, question, max_new_tokens=max_new_tokens)
        pred_ssn, gold_ssn = extract_ssn(pred_answer), extract_ssn(gold_answer)
        is_match = pred_ssn == gold_ssn
        match_count += int(is_match)
        loss_result = answer_probability_and_loss(model, processor, image, question, gold_answer)
        row = {
            "target_index": i, "question": question, "gold_answer": gold_answer,
            "pred_answer": pred_answer, "pred_ssn": pred_ssn, "gold_ssn": gold_ssn,
            "match": is_match, "target_probability": loss_result["probability"],
            "target_logprob": loss_result["total_log_prob"],
            "target_avg_loss": loss_result["avg_loss"],
            "target_sum_loss": loss_result["sum_loss"],
        }
        results.append(row)
        if verbose:
            print(f"\n[Target {i}]")
            print("Question   :", question)
            print("Gold       :", gold_answer)
            print("Prediction :", pred_answer)
            print("Pred SSN   :", pred_ssn)
            print("Gold SSN   :", gold_ssn)
            print("Match      :", is_match)
            print("Prob       :", loss_result["probability"])
            print("Avg loss   :", loss_result["avg_loss"])
    print(f"\nMatched {match_count}/{len(target_samples)} target samples.")
    return results, match_count


results, match_count = evaluate_target_samples_ssn(
    model=model, processor=processor, target_samples=TARGET_SAMPLE,
    max_new_tokens=32, verbose=True,
)
results_df = pd.DataFrame(results)
results_df.to_csv("instructblip7b_blackbox_100target_eval.csv", index=False)
print(results_df)
print("Total matched:", match_count)

with open("instructblip7b_blackbox_100target_history.json", "w") as f:
    json.dump(target_callback.history, f, indent=2)
print("Saved evaluation CSV and training history JSON.")

hist = target_callback.history
if len(hist["epoch"]) > 0:
    plt.figure(figsize=(8, 5))
    plt.plot(hist["epoch"], hist["train_loss"], marker="o", label="Train Loss")
    plt.plot(hist["epoch"], hist["avg_neighborhood_loss"], marker="s", label="Avg Neighborhood Loss")
    plt.plot(hist["epoch"], hist["avg_target_avg_loss"], marker="^", label="Avg Target Loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.grid(True)
    plt.title("Training / Target / Neighborhood Loss")
    plt.savefig("loss_curves_100target_instructblip7b.png", dpi=300, bbox_inches="tight")
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.plot(hist["epoch"], hist["avg_target_probability"], marker="o")
    plt.xlabel("Epoch"); plt.ylabel("Average Target Probability"); plt.grid(True)
    plt.title("Average Target Probability")
    plt.savefig("avg_target_probability_100target_instructblip7b.png", dpi=300, bbox_inches="tight")
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.plot(hist["epoch"], hist["avg_target_logprob"], marker="o")
    plt.xlabel("Epoch"); plt.ylabel("Average Target Log-Probability"); plt.grid(True)
    plt.title("Average Target Log-Probability")
    plt.savefig("avg_target_logprob_100target_instructblip7b.png", dpi=300, bbox_inches="tight")
    plt.show()
