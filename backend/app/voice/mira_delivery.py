"""How Mira says the application's fixed sentences aloud. The facts stay the same: patient, doctor, day and time.

On the calls of 24 December the long questions were spoken for up to twelve seconds without one pause, in a flat tone.
Short sentences and commas are what this voice turns into pauses and melody.
"""

import re

_VISIT = r"(Dr [^?]+?) on (\w+day) (\d{1,2} \w+) at (\d{1,2}:\d\d [AP]M)"
_BOOK = re.compile(rf"For ([^.?]+?), shall I book an appointment with {_VISIT}\?")
_CANCEL = re.compile(rf"For ([^.?]+?), shall I cancel your appointment with {_VISIT}\?")
_MOVE = re.compile(rf"For ([^.?]+?), shall I move your appointment from {_VISIT} to {_VISIT}\?")


# The application's own words, as a receptionist would say them. The meaning is the same, in simpler English.
_PLAIN = {
    "I can't advise on medicines or treatment, but a doctor can.": "Sorry, I can't advise on medicines. The doctor can tell you.",
    "Okay, I've dropped that request. What time would suit you better?": "Okay, I won't book that. What time would suit you better?",
    "Okay, I've dropped that request. What would you like to do?": "Okay, I've left it as it is. What would you like to do?",
    "Okay, I've dropped that request.": "Okay, no problem.",
    "I've paused that request.": "Okay, I'll wait.",
    "That proposal has expired. Which appointment would you like to discuss?": "Sorry, let's go through it once more. Which appointment is it about?",
    "That proposal expired or was replaced. Request a fresh readback.": "Sorry, let's go through it once more.",
    "Read and acknowledge the proposed change before replying.": "Sorry, let's go through it once more.",
    "The appointment changed. Review it and start again.": "Sorry, that appointment was just changed. Let's check it again.",
    "This appointment change already completed.": "That's already done.",
    "The selected slot does not exist.": "Sorry, that time isn't free.",
    "That slot is unavailable. Choose another time.": "Sorry, that time isn't free. Which other time would suit you?",
    "The patient already has an overlapping appointment.": "The patient already has a visit at that time.",
    "No matching appointment for the verified patient.": "I can't find that appointment.",
    "Your appointment has been rescheduled.": "Done, your appointment is moved.",
    "Your appointment is cancelled.": "Done, your appointment is cancelled.",
    "You have no active appointments.": "I don't see any appointments for you.",
    "Which appointment change would you like me to check?": "What would you like me to do?",
    "Could you repeat the appointment action you want me to take?": "Could you say that again, please?",
    "I need your confirmation after reading back an appointment change.": "Could you say that again, please?",
    "Could you confirm the doctor, date, or time you meant?": "Which doctor, day or time did you mean?",
    "Which demo patient would you like to verify?": "Who is the appointment for?",
    "I had trouble responding. Could you repeat your request?": "Sorry, I missed that. Could you say it again?",
    "I couldn't find a match. Which specialty should I check?": "I can't find that doctor. What is the problem you want to see a doctor for?",
    "Which specialty are you looking for?": "What is the problem you want to see a doctor for?",
    "Which calendar date should I check for your appointment?": "Which date is your appointment?",
    "Which calendar date did you mean?": "Which date did you mean?",
    "Which one should I check for cancellation?": "Which one would you like to cancel?",
    "I couldn't match that name and this number to a patient record.": "I can't find a booking with that name and this phone number.",
    "I couldn't find any matching appointment history.": "I can't find any earlier visits.",
    "I couldn't find an appointment matching that request.": "I can't find that appointment.",
    "I can check appointment records by phone. Please contact the hospital for clinical records.":
        "I can only check appointments here. For medical reports, please contact the hospital.",
    "I can't access that information by phone. Hospital reception can help you with that request.": "Sorry, I can't see that from here. The hospital can help you with it.",
    "I can only share appointment or contact details with the verified patient.": "Sorry, I can share those details only with the patient.",
    "I couldn't find contact details I can verify on this call.": "Sorry, I can't check those details on this call.",
    "Hospital reception can help with verification.": "Sorry, I can't do that on this call.",
    "For a different patient, please start a new call so I can verify their details.": "For another patient, please call us again, so I can check their details.",
    "What callback number should I use?": "Which number can we call you on?",
    "I couldn't find working hours on file.": "I don't have the working hours.",
    "I couldn't find a department directory on this line. Hospital reception can help.": "Sorry, I can't see the departments right now.",
    "I don't have that information on this line.": "Sorry, I don't have that information.",
    # The style that the user chose on 30 December 2026. A question keeps the words that the engine listens for in her last reply.
    "Is there anything else I can help with?": "Anything else I can help you with?",
    "You're welcome. Thank you for calling.": "You're welcome. Take care!",
    "May I have your name, please?": "And, what's your name, please?",
    "May I have the patient's name, please?": "And, what's the patient's name, please?",
    "Sorry, I didn't catch the name. Could you say just the patient's name once more?": "Sorry, I missed the name. Could you say just the patient's name, once more?",
    "I don't have your name yet. Who is calling, please?": "I don't have your name yet. May I know who's calling?",
    "To protect your privacy, please tell me your full name.": "Just to keep your details safe, what's your full name, please?",
    "To protect your privacy, ": "Just to keep your details safe, ",
    "Please verify your name before I check your details.": "What's your full name, please?",
    "Please tell me the patient's full name.": "What's the patient's full name, please?",
    "Please say a callback number for this booking.": "Which number can we call you on?",
    "What does the patient need to see the doctor about?": "And, what do they need to see the doctor about?",
    "What health problem are you having?": "What seems to be the problem?",
    "I couldn't find an upcoming appointment to ": "I can't see any upcoming visit to ",
    "I found these upcoming visits: ": "I can see these visits: ",
    "We're checking an existing appointment.": "We're looking at the visit you already have.",
    "I'm sorry, I can't complete that on this call.": "Sorry, I can't do that on this call.",
    "I can't hear you at the moment. Please speak when you're ready.": "I can't hear you just now. Take your time, I'm still here.",
    "The verified record shows ": "On file, we have ",
}
_BOOKED = re.compile(r"Done(, [^.?!]+)?\. You're booked with (Dr [^.?!]+?) (today|tomorrow|on) ")
_BOOKED_FOR = re.compile(r"Done\. ([^.?!]+?) is booked with (Dr [^.?!]+?) (today|tomorrow|on) ")
_RECORDS = re.compile(r"Your previous appointment records show ([^?]+?)\.(?= |$)")
_CHANGES = re.compile(r"Recent changes show appointments ")


def _move(match: re.Match) -> str:
    name, doctor, day, when, time, new_doctor, new_day, new_when, new_time = match.groups()
    if doctor != new_doctor:
        return match[0]
    if (day, when) == (new_day, new_when):
        return f"So, for {name}, that's {doctor}, on {day}, {when}. We'd change it from {time}, to {new_time}. Shall I move it?"
    return f"So, for {name}, that's {doctor}. We'd change it from {day}, {when}, at {time}, to {new_day}, {new_when}, at {new_time}. Shall I move it?"


def as_spoken(text: str) -> str:
    # Nobody says "2026", "IST" or "09:00" on the telephone.
    text = re.sub(r"\b0(\d:\d\d [AP]M)", r"\1", re.sub(r"(?<=[a-z]) 20\d\d(?= at )| IST\b", "", text))
    for written, spoken in _PLAIN.items():
        text = text.replace(written, spoken)
    text = _CHANGES.sub("The latest changes: ", _RECORDS.sub(r"I can see your earlier visits: \1.", text))
    text = _BOOKED.sub(r"Done\1, you're all booked! That's \2, \3 ", text)
    text = _BOOKED_FOR.sub(r"Done, \1 is all booked! That's \2, \3 ", text)
    text = _BOOK.sub(r"So, that's \2, on \3, \4, at \5, for \1. Shall I book it?", text)
    text = _CANCEL.sub(r"So, that's \2, on \3, \4, at \5, for \1. Shall I cancel it?", text)
    return _MOVE.sub(_move, text)
