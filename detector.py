import torch
import torch.nn as nn
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
from faster_whisper import WhisperModel
import httpx
import numpy as np
import re
import json

class SpoofDetectorHead(nn.Module):
    def __init__(self, base_model="MelodyMachine/Deepfake-audio-detection-V2", alpha=0.6):
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(base_model)
        self.model = AutoModelForAudioClassification.from_pretrained(base_model).to(self.device)
        self.model.eval()

        self.fake_idx = self._resolve_fake_index()
        self.alpha = alpha
        self.smoothed_score = None

    def _resolve_fake_index(self) -> int:
        id2label = getattr(self.model.config, "id2label", {})
        for idx, label in id2label.items():
            if any(tag in str(label).lower() for tag in ("fake", "spoof", "ai", "synthetic")):
                return int(idx)
        return 1

    def reset(self):
        self.smoothed_score = None

    def forward(self, audio_array: np.ndarray) -> float:
        if audio_array is None or len(audio_array) < 1600:
            return 0.0

        audio_array = np.asarray(audio_array, dtype=np.float32)
        inputs = self.feature_extractor(
            audio_array,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[0]
            raw_prob = float(probs[self.fake_idx].item())

        if self.smoothed_score is None:
            self.smoothed_score = raw_prob
        else:
            self.smoothed_score = (self.alpha * raw_prob) + ((1.0 - self.alpha) * self.smoothed_score)

        return float(self.smoothed_score)

import json

class SemanticAnalyzer:
    def __init__(self):
        self.whisper = WhisperModel("base.en", device="cpu", compute_type="int8")
        self.ollama_url = "http://localhost:11434/api/generate"

        # Explicit critical threat patterns (Instant 1.0)
        self.critical_patterns = [
            r"\b(otp|one time password|pin|upi pin|atm pin|password|passcode|cvv)\b",
            r"\b(credit card|debit card|card number|expiry date|card details)\b",
            r"\b(transfer money|send rupees|bank transfer|gpay|phonepe|paytm|wire transfer)\b",
            r"\b(arrested|police custody|accident|bail money|emergency transfer|kidnap)\b"
        ]

        # Domain Guard: Keywords that justify fraud analysis
        # If NONE of these exist in the sentence, it is 100% safe casual talk.
        self.suspicious_domain_tokens = {
            "card", "credit", "debit", "cvv", "otp", "pin", "password", "passcode",
            "bank", "account", "transfer", "money", "rupees", "cash", "wire", "gpay",
            "phonepe", "paytm", "police", "arrest", "court", "bail", "jail", "urgent",
            "emergency", "blocked", "verify", "confidential"
        }

    def transcribe(self, audio_array: np.ndarray) -> str:
        rms_energy = np.sqrt(np.mean(audio_array**2))
        if rms_energy < 0.005:
            return "[Silence]"

        segments, _ = self.whisper.transcribe(
            audio_array,
            beam_size=1,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=500),
            condition_on_previous_text=False
        )
        return " ".join([seg.text for seg in segments]).strip()

    async def analyze_intent(self, text: str) -> float:
        if not text or len(text.split()) < 2:
            return 0.0

        clean_text = text.lower().strip()
        words = set(re.findall(r'\b\w+\b', clean_text))

        # STEP 1: DOMAIN GUARD
        # If the sentence has NO suspicious or financial words, return 0.0 immediately.
        if not words.intersection(self.suspicious_domain_tokens):
            print(f"  [Intent Engine] Non-sensitive talk ('{clean_text}') -> 0.0 Safe")
            return 0.0

        # STEP 2: DETERMINISTIC THREAT MATCH
        # If critical credentials or financial extraction are explicitly demanded -> 1.0
        for pattern in self.critical_patterns:
            if re.search(pattern, clean_text):
                print(f"  [Intent Engine] Critical threat pattern triggered -> 1.0 Alert")
                return 1.0

        # STEP 3: CONSTRAINED JSON EVALUATION (Edge cases containing suspicious words)
        prompt = (
            f"Analyze this statement: \"{text}\". "
            f"Does the speaker demand confidential credentials, OTPs, bank transfers, or extortion money? "
            f"Respond strictly in valid JSON format: {{\"threat\": true}} or {{\"threat\": false}}"
        )

        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                response = await client.post(
                    self.ollama_url,
                    json={
                        "model": "phi3:mini",
                        "prompt": prompt,
                        "format": "json",
                        "stream": False,
                        "options": {"temperature": 0.0}
                    }
                )
                raw_json = response.json().get("response", "{}")
                data = json.loads(raw_json)
                
                if data.get("threat") is True:
                    return 0.90
                return 0.0

        except Exception as e:
            print(f"  [Ollama Error/Fallback]: {e}")
            return 0.0