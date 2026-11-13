# One place for the indoor vocabulary and how it is scored.
#   INDOOR     : class names baked into the YOLOE head, in class-id order
#   VOCABS     : prompt sets; v2 averages the embeddings of a few synonyms
#   EVAL_GROUPS: eval group -> Open Images V7 boxable classes (box ground truth)
#   IMG_ONLY   : groups OIV7 only labels at image level (scored as image-level AP)
#   PRED2G     : our class name -> eval groups it is scored under
#   OIV2G      : OIV7 class name -> eval groups (for the supervised baseline)

NAV = ["door", "open door", "glass door", "elevator", "elevator door", "escalator",
       "stairs", "handrail", "exit sign", "wet floor sign"]
LIVING = ["person", "dog", "cat"]
FURNITURE = ["chair", "office chair", "armchair", "stool", "bench", "table", "desk",
             "coffee table", "sofa", "bed", "cabinet", "wardrobe", "chest of drawers",
             "nightstand", "shelf", "bookcase"]
APPLIANCES = ["television", "refrigerator", "microwave", "oven", "gas stove", "range hood",
              "dishwasher", "washing machine", "air conditioner", "electric fan",
              "ceiling fan", "vacuum cleaner", "kettle"]
ELECTRONICS = ["laptop", "computer monitor", "keyboard", "computer mouse", "mobile phone",
               "tablet computer", "printer", "speaker", "remote control"]
KITCHEN = ["cup", "mug", "bottle", "wine glass", "bowl", "plate", "cooking pot",
           "frying pan", "kitchen knife", "cutting board"]
BATHROOM = ["toilet", "sink", "bathtub", "shower", "mirror", "towel", "toilet paper"]
DECOR = ["lamp", "ceiling light", "chandelier", "painting", "picture frame", "clock", "vase",
         "curtain", "window blind", "rug", "pillow", "blanket", "potted plant", "candle"]
STRUCTURE = ["window", "light switch", "power outlet", "radiator", "fireplace"]
MISC = ["box", "trash can", "handbag", "backpack", "suitcase", "book", "umbrella", "shoes",
        "basket", "stuffed toy", "fire extinguisher", "whiteboard"]
INDOOR = NAV + LIVING + FURNITURE + APPLIANCES + ELECTRONICS + KITCHEN + BATHROOM + DECOR + STRUCTURE + MISC
assert len(INDOOR) == len(set(INDOOR)), "duplicate class name"

PROMPTS_V2 = {
    "open door": ["open door", "doorway"],
    "stairs": ["stairs", "staircase", "steps", "stairway"],
    "handrail": ["handrail", "railing", "banister"],
    "exit sign": ["exit sign", "emergency exit sign"],
    "sofa": ["sofa", "couch"],
    "chest of drawers": ["chest of drawers", "dresser"],
    "television": ["television", "tv"],
    "microwave": ["microwave", "microwave oven"],
    "electric fan": ["electric fan", "fan"],
    "computer monitor": ["computer monitor", "monitor"],
    "mobile phone": ["mobile phone", "cell phone", "smartphone"],
    "speaker": ["speaker", "loudspeaker"],
    "cooking pot": ["cooking pot", "pot"],
    "ceiling light": ["ceiling light", "ceiling lamp"],
    "painting": ["painting", "wall art"],
    "rug": ["rug", "carpet"],
    "potted plant": ["potted plant", "houseplant"],
    "power outlet": ["power outlet", "electrical socket"],
    "trash can": ["trash can", "garbage bin", "waste bin"],
    "shoes": ["shoes", "sneakers"],
    "stuffed toy": ["stuffed toy", "teddy bear"],
    "box": ["box", "cardboard box"],
}
VOCABS = {"v1": {}, "v2": PROMPTS_V2}

EVAL_GROUPS = {
    "person": ["Person", "Man", "Woman", "Boy", "Girl"], "dog": ["Dog"], "cat": ["Cat"],
    "door": ["Door"], "stairs": ["Stairs"], "window": ["Window"],
    "chair": ["Chair"], "stool": ["Stool"], "bench": ["Bench"],
    "table": ["Table", "Kitchen & dining room table", "Coffee table", "Desk"],
    "sofa": ["Couch", "Studio couch"], "bed": ["Bed", "Infant bed"],
    "cabinet": ["Cabinetry", "Cupboard", "Filing cabinet"], "chest of drawers": ["Chest of drawers"],
    "wardrobe": ["Wardrobe"], "nightstand": ["Nightstand"], "shelf": ["Shelf", "Bookcase"],
    "television": ["Television"], "refrigerator": ["Refrigerator"], "microwave": ["Microwave oven"],
    "oven": ["Oven"], "gas stove": ["Gas stove"], "dishwasher": ["Dishwasher"],
    "washing machine": ["Washing machine"], "fan": ["Mechanical fan", "Ceiling fan"], "kettle": ["Kettle"],
    "laptop": ["Laptop"], "monitor": ["Computer monitor"], "keyboard": ["Computer keyboard"],
    "mouse": ["Computer mouse"], "phone": ["Mobile phone"], "tablet": ["Tablet computer"],
    "printer": ["Printer"], "remote": ["Remote control"],
    "cup": ["Mug", "Coffee cup"], "bottle": ["Bottle"], "wine glass": ["Wine glass"],
    "bowl": ["Bowl"], "plate": ["Plate"], "frying pan": ["Frying pan", "Wok"],
    "knife": ["Kitchen knife"], "cutting board": ["Cutting board"],
    "toilet": ["Toilet"], "sink": ["Sink"], "bathtub": ["Bathtub"], "shower": ["Shower"],
    "mirror": ["Mirror"], "towel": ["Towel"], "toilet paper": ["Toilet paper"],
    "lamp": ["Lamp"], "picture frame": ["Picture frame"], "clock": ["Clock", "Wall clock"],
    "vase": ["Vase"], "curtain": ["Curtain"], "window blind": ["Window blind"], "pillow": ["Pillow"],
    "potted plant": ["Houseplant", "Flowerpot"], "candle": ["Candle"], "fireplace": ["Fireplace"],
    "light switch": ["Light switch"], "power outlet": ["Power plugs and sockets"],
    "box": ["Box"], "trash can": ["Waste container"], "handbag": ["Handbag"], "backpack": ["Backpack"],
    "suitcase": ["Suitcase"], "book": ["Book"], "umbrella": ["Umbrella"], "shoes": ["Footwear"],
    "stuffed toy": ["Teddy bear"], "whiteboard": ["Whiteboard"],
}
IMG_ONLY = {"elevator": ["Elevator"], "escalator": ["Escalator"], "handrail": ["Handrail"]}

_ALIAS = {  # our class -> eval groups, where the names differ
    "open door": ["door"], "glass door": ["door"], "elevator door": ["door", "elevator"],
    "office chair": ["chair"], "armchair": ["chair"], "desk": ["table"], "coffee table": ["table"],
    "bookcase": ["shelf"], "electric fan": ["fan"], "ceiling fan": ["fan"],
    "computer monitor": ["monitor"], "computer mouse": ["mouse"], "mobile phone": ["phone"],
    "tablet computer": ["tablet"], "remote control": ["remote"], "mug": ["cup"],
    "kitchen knife": ["knife"], "painting": ["picture frame"],
}
_ALL_GROUPS = set(EVAL_GROUPS) | set(IMG_ONLY)
PRED2G = {n: _ALIAS.get(n, [n] if n in _ALL_GROUPS else []) for n in INDOOR}
OIV2G = {}
for _g, _src in EVAL_GROUPS.items():
    for _n in _src:
        OIV2G.setdefault(_n, []).append(_g)
