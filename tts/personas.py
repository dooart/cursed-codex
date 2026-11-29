import argparse

PERSONAS = {
    "ray": {
        "name": "Ray 'The Hammer' McManus",
        "llm_module": "07_direct",
        "voice_path": "./voice.safetensors",
        "description": "Retired Liverpool football commentator.",
    },
    "f1_engineer": {
        "name": "F1 Race Engineer",
        "llm_module": "07_direct",
        "voice_path": "./personas/f1_engineer.safetensors",
        "description": "Calm, clipped Formula 1 pit-wall telemetry voice.",
    },
    "attenborough": {
        "name": "Nature Documentarian",
        "llm_module": "07_direct",
        "voice_path": "./personas/attenborough.safetensors",
        "description": "Hushed, reverent wildlife documentary narrator.",
    },
    "golf_whisperer": {
        "name": "Golf Whisperer",
        "llm_module": "07_direct",
        "voice_path": "./personas/golf_whisperer.safetensors",
        "description": "Quiet, tension-filled Augusta National commentary.",
    },
}


def get_persona(name="ray"):
    """Return persona profile dict, raising ValueError for unknown personas."""
    if name not in PERSONAS:
        available = ", ".join(sorted(PERSONAS))
        raise ValueError(f"Unknown persona {name!r}. Available: {available}")
    return PERSONAS[name]


def parse_persona_arg(argv=None):
    """Parse --persona CLI flag, defaulting to 'ray'."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--persona", default="ray", choices=sorted(PERSONAS))
    args, _ = parser.parse_known_args(argv)
    return args.persona
