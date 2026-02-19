import edge_tts
import asyncio
import os
import tempfile
import pygame
import time

VOICE = "en-IN-NeerjaNeural"

pygame.mixer.init()

async def speak_async(text: str):
    if not text.strip():
        return

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as fp:
        filename = fp.name

    try:
        communicate = edge_tts.Communicate(
            text,
            VOICE,
            rate="-10%",
            pitch="-2Hz"
        )

        await communicate.save(filename)

        pygame.mixer.music.load(filename)
        pygame.mixer.music.play()

        # Wait until playback finishes
        while pygame.mixer.music.get_busy():
            await asyncio.sleep(0.1)

        pygame.mixer.music.stop()
        pygame.mixer.music.unload()

        # small delay so Windows releases file
        time.sleep(0.2)

    finally:
        try:
            if os.path.exists(filename):
                os.remove(filename)
        except:
            pass


def speak(text: str):
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            asyncio.create_task(speak_async(text))
        else:
            loop.run_until_complete(speak_async(text))
    except RuntimeError:
        asyncio.run(speak_async(text))
