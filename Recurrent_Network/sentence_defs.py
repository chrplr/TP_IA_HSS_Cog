# Word categories and sentence templates, after Elman (1990), Tables 3 and 4.
# The article only gives examples of each category; some words were added here.

categories = {
    "NOUN-HUM": ["man", "woman", "boy", "girl"],
    "NOUN-ANIM": ["cat", "mouse", "dog"],
    "NOUN-INANIM": ["book", "rock", "car"],
    "NOUN-AGRESS": ["dragon", "monster", "lion"],
    "NOUN-FRAG": ["glass", "plate"],
    "NOUN-FOOD": ["cookie", "bread", "sandwich"],
    "VERB-INTRAN": ["think", "sleep", "exist"],
    "VERB-TRAN": ["see", "chase", "like"],
    "VERB-AGPAT": ["move", "break"],
    "VERB-PERCEPT": ["smell", "see"],
    "VERB-DESTROY": ["break", "smash"],
    "VERB-EAT": ["eat"],
}

templates = [
    ["NOUN-HUM", "VERB-EAT", "NOUN-FOOD"],
    ["NOUN-HUM", "VERB-PERCEPT", "NOUN-INANIM"],
    ["NOUN-HUM", "VERB-DESTROY", "NOUN-FRAG"],
    ["NOUN-HUM", "VERB-INTRAN"],
    ["NOUN-HUM", "VERB-TRAN", "NOUN-HUM"],
    ["NOUN-HUM", "VERB-AGPAT", "NOUN-INANIM"],
    ["NOUN-HUM", "VERB-AGPAT"],
    ["NOUN-ANIM", "VERB-EAT", "NOUN-FOOD"],
    ["NOUN-ANIM", "VERB-TRAN", "NOUN-ANIM"],
    ["NOUN-ANIM", "VERB-AGPAT", "NOUN-INANIM"],
    ["NOUN-ANIM", "VERB-AGPAT"],
    ["NOUN-INANIM", "VERB-AGPAT"],
    ["NOUN-AGRESS", "VERB-DESTROY", "NOUN-FRAG"],
    ["NOUN-AGRESS", "VERB-EAT", "NOUN-HUM"],
    ["NOUN-AGRESS", "VERB-EAT", "NOUN-ANIM"],
    ["NOUN-AGRESS", "VERB-EAT", "NOUN-FOOD"],
]
