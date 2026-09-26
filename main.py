from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
import numpy as np
from detector import SpoofDetectorHead, SemanticAnalyzer
import asyncio
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

app = FastAPI()
acoustic_engine = SpoofDetectorHead()
semantic_engine = SemanticAnalyzer()

# Serve the frontend UI
@app.get("/")
async def get_ui():
   return FileResponse("index.html")

@app.websocket("/ws/stream")
async def audio_stream_endpoint(websocket: WebSocket):
    await websocket.accept()
    buffer = np.array([], dtype=np.float32)
    SAMPLE_RATE = 16000
    CHUNK_DURATION = 3.0  # Analyze every 3 seconds

    # Initialize dynamic VAD tracking variables
    buffer = np.array([], dtype=np.float32)
    is_speaking = False
    silence_timer = 0.0
    SAMPLE_RATE = 16000

    try:
        while True:
            data = await websocket.receive_bytes()
            incoming_chunk = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
            
            # 1. Calculate the volume of the current micro-chunk
            rms_energy = np.sqrt(np.mean(incoming_chunk**2))
            
            # 2. Dynamic Audio Buffering
            if rms_energy > 0.005:  # Audio volume is above ambient noise
                is_speaking = True
                silence_timer = 0.0
                buffer = np.append(buffer, incoming_chunk)
            elif is_speaking:       # Audio drops to silence
                silence_timer += len(incoming_chunk) / SAMPLE_RATE
                buffer = np.append(buffer, incoming_chunk)
                
                # Trigger inference if silence lasts 0.8s OR if caller speaks for 10s non-stop
                if silence_timer >= 0.8 or len(buffer) >= SAMPLE_RATE * 10.0:
                    
                    # Only process if the captured sentence is at least 1 second long
                    if len(buffer) >= SAMPLE_RATE * 1.0:
                        eval_audio = buffer.copy()
                        
                        # --- 3. Evaluate Engines (Background Threaded) ---
                        spoof_prob = await asyncio.to_thread(acoustic_engine, eval_audio)
                        transcript = await asyncio.to_thread(semantic_engine.transcribe, eval_audio)
                        
                        if transcript == "[Silence]" or transcript == "":
                            intent_risk = 0.0
                            transcript_display = "[Silence]"
                        else:
                            intent_risk = await semantic_engine.analyze_intent(transcript)
                            transcript_display = transcript

                        # --- 4. Apply the Risk Architecture Matrix ---
                        voice_risk_high = spoof_prob >= 0.65
                        action_impact_high = intent_risk >= 0.65

                        if not voice_risk_high and not action_impact_high:
                            verdict = "Continue"
                            flagged = False
                        elif voice_risk_high and not action_impact_high:
                            verdict = "Warn and continue monitoring"
                            flagged = True
                        elif not voice_risk_high and action_impact_high:
                            verdict = "Required trusted-device verification"
                            flagged = True
                        else:
                            verdict = "Hold the action and verify it separately"
                            flagged = True

                        await websocket.send_json({
                            "transcript": transcript_display,
                            "spoof_score": round(spoof_prob, 3),
                            "intent_score": round(intent_risk, 3),
                            "verdict": verdict,
                            "flagged": flagged
                        })

                    # Reset the VAD buffer for the next sentence
                    is_speaking = False
                    silence_timer = 0.0
                    buffer = np.array([], dtype=np.float32)
    except WebSocketDisconnect:
        pass