"""Likely names behind words that recognition wrote down differently, for callers with any accent.

These are hints for the model. They never change the caller's words or authorize a change.
"""

import re
from difflib import SequenceMatcher

# Common spoken problems and requests in Indian English. Recognition is told to expect them.
HEALTH_TERMS = [
    "appointment", "reschedule", "loose motion", "body pain", "knee pain", "back pain", "chest pain", "stomach pain",
    "giddiness", "vomiting", "skin rash", "sugar", "BP", "check-up",
]
SOUNDS = (("tion", "sn"), ("sion", "sn"), ("ph", "f"), ("bh", "b"), ("dh", "d"), ("th", "t"), ("kh", "k"), ("gh", "g"),
          ("sh", "s"), ("ch", "s"), ("ck", "k"), ("j", "s"), ("z", "s"), ("x", "ks"), ("q", "k"), ("c", "k"), ("w", "v"),
          ("p", "b"), ("t", "d"), ("g", "k"), ("f", "b"), ("v", "b"), ("y", ""), ("h", ""))
CLOSE = .8  # A whole name.
VERY_CLOSE = .88  # One word of a name, or a short name, has less evidence.


def sound_key(text: str) -> str:
    """Consonants with the pairs merged that accents and telephone audio confuse most: p/b, t/d, v/w, s/sh/z."""
    text = re.sub(r"[^a-z]", "", text.casefold())
    for spelling, sound in SOUNDS:
        text = text.replace(spelling, sound)
    return re.sub(r"(.)\1+", r"\1", re.sub(r"[aeiou]", "", text))


def similarity(heard: str, name: str) -> float:
    return (.6 * SequenceMatcher(None, sound_key(heard), sound_key(name)).ratio()
            + .4 * SequenceMatcher(None, heard.casefold(), name.casefold()).ratio())


def from_word_list(name: str, listed: set[str]) -> bool:
    """A name that is on the word list, or nearly. Then the list may have caused it."""
    return any(part == word or min(len(part), len(word)) >= 5 and SequenceMatcher(None, part, word).ratio() >= .85
               for part in re.findall(r"[a-z]+", name.casefold()) for word in listed)


_HOURS = "one two three four five six seven eight nine ten eleven twelve".split()
_MINUTES = {0: "", 15: " fifteen", 30: " thirty", 45: " forty five"}


def likely_time(words: str, offered: list[int]) -> int | None:
    """The one offered time that these words sound like: "the name name works for me" after an offer of 9 AM and 9:30 AM."""
    parts = words.split()
    scores = []
    for time in offered:
        spoken = f"{_HOURS[(time // 60 - 1) % 12]}{_MINUTES.get(time % 60, '')} {'am' if time < 720 else 'pm'}"
        scores.append((max((similarity(heard, spoken) for size in (1, 2, 3) for start in range(len(parts) - size + 1)
                            if len(heard := " ".join(parts[start:start + size])) >= 4), default=0), time))
    scores.sort(reverse=True)
    return scores[0][1] if scores and scores[0][0] >= CLOSE and (len(scores) == 1 or scores[0][0] - scores[1][0] >= .08) else None


COMMON_NAMES = frozenset("""kishore krishna suresh ramesh mahesh ganesh rajesh mukesh naresh dinesh lokesh yogesh umesh hitesh nitesh ritesh jignesh santosh prakash
vikash vikram ashok anand arvind aravind govind gopal harish girish satish jagdish manish ashish rakesh kamlesh sandeep pradeep kuldeep deepak vivek vinod vinay
vijay sanjay ajay abhay uday sachin nitin jatin rohit mohit sumit amit ankit rahul varun tarun arjun karthik kartik naveen praveen sathish senthil murugan
selvam kumar rajan mohan sohan rohan rajiv sanjeev rajeev sunil anil nikhil akhil akash gaurav saurabh sourav pranav raghav madhav aditya surya chandra
hemant vasant shankar shekhar sridhar srinivas venkatesh balaji bharath bharat dhanush harsha imran irfan salman farhan arman rizwan joseph thomas george
edwin kevin melvin robin priya divya kavya ramya sowmya vidya sandhya lakshmi saraswathi parvathi gayathri revathi malathi shanthi bharathi sunitha savitha
kavitha anitha geetha seetha latha sudha radha usha asha nisha isha disha trisha anusha natasha pooja sneha swetha shweta neha megha rekha sangeetha
deepika radhika ambika monika kanika sonika anjali sonali rupali vaishali pallavi madhavi janaki meenakshi kamala vimala nirmala sharmila urmila shreya
fatima ayesha farida shabana mary teresa""".split())


def likely_name(name: str) -> str | None:
    """The one common name that differs in a single letter from a name that nobody has: "Tishore" is Kishore. Ask before using it."""
    heard = name.casefold()
    if len(heard) < 6 or not heard.isalpha() or heard in COMMON_NAMES:
        return None
    close = [known for known in COMMON_NAMES if len(known) == len(heard) and sum(a != b for a, b in zip(known, heard)) == 1]
    return close[0].capitalize() if len(close) == 1 else None


def likely_doctors(text: str, doctors: list[str]) -> list[tuple[str, str]]:
    """(heard, doctor) for up to three phrases that sound like a doctor's name but are written differently."""
    words = re.findall(r"[A-Za-z']+", text)
    spoken = {word.casefold() for word in words}
    found: dict[str, tuple[float, str]] = {}
    for doctor in doctors:
        name = re.sub(r"^dr\.?\s+", "", doctor, flags=re.I)
        parts = name.split()
        if any(part.casefold() in spoken for part in parts):
            continue  # Heard correctly, at least in part.
        for target, limit in [(name, CLOSE if len(sound_key(name)) > 3 else VERY_CLOSE), *((part, VERY_CLOSE) for part in parts if len(part) > 4)]:
            size = len(target.split())
            for start in range(len(words) - size + 1):
                heard = " ".join(words[start:start + size])
                if len(heard) >= 5 and (score := similarity(heard, target)) >= limit and score > found.get(doctor, (0, ""))[0]:
                    found[doctor] = score, heard
    ranked = sorted(((score, heard, doctor) for doctor, (score, heard) in found.items()), reverse=True)
    return [(heard, doctor) for _, heard, doctor in ranked[:3]]
