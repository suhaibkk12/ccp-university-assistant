"""Create the fine-tuning examples and the test questions.

Ten handbook sections (HELD_OUT) are used only in the test, so the test shows
whether the model can use facts it never saw during training.
"""
import json
import random

from assistant.config import ROOT
from assistant.prompts import RESULT, SYSTEM
from assistant.rag import Retriever, load_sections
from assistant.tools import TUITION, FIXED_CHARGES

# section: [(answer, [questions])]
TRAIN_QA = {
 "Admission requirements": [
  ("BS and BBA applicants need at least 60% marks in intermediate or an equivalent qualification.", ["What marks do I need for BS admission?", "Can I apply for BBA with 55% in intermediate?"]),
  ("MS applicants need a four-year degree with a CGPA of at least 2.50.", ["What is required for MS admission?", "My CGPA is 2.60, can I apply for the MS?"])],
 "Application deadlines": [
  ("Applications for the Fall semester close on 31 July.", ["When do Fall applications close?", "Last date to apply for Fall?"]),
  ("Applications for the Spring semester close on 15 December.", ["What is the deadline for Spring admission?", "Can I still apply for Spring on 20 December?"])],
 "Application fee": [("The application processing fee is Rs. 2,000 and it is not refundable.", ["How much is the application fee?", "Will I get my application fee back if I am rejected?", "cost of applying"])],
 "Tuition rates": [
  ("Tuition for BS Computer Science is Rs. 6,500 per credit hour.", ["What is the per credit hour fee for computer science?", "BS CS tuition rate?"]),
  ("Tuition for BBA is Rs. 5,800 per credit hour.", ["How much does one BBA credit hour cost?", "tell me the BBA rate"])],
 "Fixed semester charges": [("Every student pays fixed charges of Rs. 8,000 per semester for registration, library and student activities.", ["What are the fixed charges each semester?", "What do the fixed charges cover?", "Do I pay anything besides tuition every semester?"])],
 "Late payment": [
  ("The late payment fine is Rs. 1,000 per week, up to a maximum of Rs. 4,000.", ["What is the fine for paying fees late?", "How much extra do I pay if my fee is late?", "maximum late fee"]),
  ("Students with unpaid fees after week six cannot sit the midterm examination.", ["Can I take the midterm if my fees are unpaid?", "What happens if I have not paid by week six?"])],
 "Refund policy": [
  ("The tuition refund is 100% in the first week and 50% in weeks two and three. There is no refund from week four onwards.", ["What is the refund policy?", "If I withdraw in week three, how much do I get back?", "Is there a refund after a month?"]),
  ("Fixed charges are never refunded.", ["Are the fixed charges refundable?"])],
 "Merit scholarship": [
  ("A semester GPA of 3.70 or above gives a 25% tuition scholarship for the next semester.", ["Which GPA do I need for a merit scholarship?", "My GPA is 3.75, do I get a scholarship?"]),
  ("A semester GPA of 3.90 or above gives a 50% tuition scholarship for the next semester.", ["How do I get the 50% scholarship?", "What scholarship do I get with a GPA of 3.95?"])],
 "Need-based aid": [("Need-based aid covers up to 75% of tuition. Submit an income statement and utility bills to the Financial Aid Office by 10 September.", ["How do I apply for need-based aid?", "My family cannot afford the fees. Is there any financial help?", "What documents are needed for financial aid?"])],
 "Course load": [
  ("The normal course load is 15 to 18 credit hours per semester, and the minimum for a full-time student is 12.", ["How many credit hours can I take?", "What is the minimum course load?"]),
  ("Students with a CGPA of 3.50 or above may take up to 21 credit hours with approval from the head of department.", ["Can I take 21 credit hours?", "Who can take extra courses in a semester?"])],
 "Attendance": [("You must attend at least 75% of classes in each course. Below this limit you receive an XF grade and cannot sit the final examination.", ["What is the attendance requirement?", "My attendance is 70%, can I sit the final?", "What does an XF grade mean?", "minimum attendance"])],
 "Adding and dropping courses": [
  ("Courses can be added or dropped without penalty until the end of the second week.", ["Until when can I add a course?", "When is the add/drop deadline?"]),
  ("A course dropped from week three to week ten appears on the transcript as W. Courses cannot be dropped after week ten.", ["Can I drop a course in week eight?", "Is it possible to drop a course in week twelve?"])],
 "Probation": [("A CGPA below 2.00 places you on academic probation. Two consecutive semesters on probation lead to dismissal.", ["When is a student put on probation?", "My CGPA is 1.90, what happens now?", "Can I be dismissed for a low CGPA?"])],
 "Repeating a course": [("You may repeat a course with grade D or F, at most twice. The better grade counts towards the CGPA.", ["Can I repeat a failed course?", "How many times can I repeat a course?", "Which grade counts after I repeat a course?"])],
 "Marks distribution": [("The course grade is made up of quizzes (10%), assignments (15%), the midterm (25%) and the final examination (50%).", ["How are marks divided in a course?", "How much is the final exam worth?", "What percentage do assignments carry?"])],
 "Missed examination": [("Submit a medical certificate within three working days. The make-up examination is held within two weeks.", ["I was ill and missed my exam. What should I do?", "Is there a make-up exam?", "How soon must I submit a medical certificate?"])],
 "Cheating": [("A student caught cheating receives an F grade in the course. A second offence leads to suspension for one year.", ["What is the punishment for cheating?", "What happens if someone cheats twice?"])],
 "Admit card": [("Bring the admit card and the university ID card to every midterm and final examination. A duplicate admit card costs Rs. 300.", ["What must I bring to the exam?", "I lost my admit card. How much is a new one?"])],
 "Borrowing books": [
  ("Undergraduate students may borrow 4 books for 14 days.", ["How many books can a BS student borrow?", "For how long can I keep a library book as an undergraduate?"]),
  ("MS students may borrow 8 books for 30 days.", ["How many books can I borrow as an MS student?"])],
 "Overdue and lost books": [("The fine for an overdue book is Rs. 20 per day. For a lost book you pay twice the current price.", ["What is the fine for returning a book late?", "I lost a library book. What do I pay?"])],
 "Hostel fees": [("A shared room costs Rs. 45,000 per semester and a single room costs Rs. 70,000. There is also a refundable security deposit of Rs. 10,000.", ["How much is the hostel?", "What is the price of a single hostel room?", "Is there a hostel deposit?"])],
 "Hostel rules": [("Hostel gates close at 10:30 pm. Guests may visit the common room between 4:00 pm and 7:00 pm.", ["What time do hostel gates close?", "Can my brother visit me in the hostel?"]),
  ("Electric heaters are not allowed in hostel rooms.", ["Can I keep a heater in my hostel room?"])],
 "Student portal": [("Go to the IT Help Desk in Block C, Room 12, with your university ID card to reset your portal password.", ["How do I reset my portal password?", "I forgot my portal password. Where do I go?"]),
  ("New students receive portal login details by email within three days of registration.", ["When will I get my portal login?"])],
 "Degree requirements": [
  ("The BS programs require 133 credit hours and a minimum CGPA of 2.00.", ["How many credit hours do I need for a BS degree?", "What CGPA do I need to graduate from BS?"]),
  ("The MS requires 30 credit hours including a thesis and a minimum CGPA of 2.50.", ["What are the requirements for the MS degree?"])],
 "Transcripts": [("An official transcript costs Rs. 1,000 and is ready in five working days. The urgent service costs Rs. 2,500 and takes one working day.", ["How do I get a transcript and what does it cost?", "How fast can I get an urgent transcript?", "transcript fee"])],
 "Internship": [("Every BS and BBA student must complete an internship of at least six weeks, normally in the summer after the sixth semester.", ["Is an internship compulsory?", "How long is the internship?"])],
 "Sibling discount": [("Each younger sibling receives a 15% tuition discount while two or more siblings study here at the same time.", ["My sister also studies here. Is there a discount?", "How much is the sibling discount?"])],
}

# Test: (section, question, words the answer must contain). "a|b" accepts either.
HELD_OUT = [
 ("Entry test", "What is the passing score of the entry test?", ["50"]),
 ("Entry test", "Does the entry test have negative marking?", ["no negative|not have|there is no|does not"]),
 ("Transfer students", "How many credit hours can I transfer from another university?", ["60"]),
 ("Fee instalments", "Can I pay my semester fee in parts?", ["two|2", "60%"]),
 ("Losing a scholarship", "When is a scholarship cancelled?", ["misconduct", "12"]),
 ("Semester freeze", "How many semesters can I freeze?", ["two|2"]),
 ("Semester freeze", "Can I freeze my first semester?", ["not|cannot|no"]),
 ("Grade review", "How much does a grade review cost?", ["1,500"]),
 ("Grade review", "How many days do I have to ask for a grade review?", ["seven|7"]),
 ("Library hours", "Is the library open on Sunday?", ["closed|not open"]),
 ("Library hours", "What time does the library close on Saturday?", ["6:00 pm|6 pm"]),
 ("Bus service", "What does the university bus cost?", ["18,000"]),
 ("Campus Wi-Fi", "How many devices can I connect to the Wi-Fi?", ["two|2"]),
 ("Final year project", "How many credit hours must I finish before the final year project?", ["96"]),
]
TEST_FEES = [("What is the fee for 16 credit hours in BS Mathematics?", "BS Mathematics", 16, 0),
             ("Calculate my BBA semester fee for 17 credits with a 25% scholarship.", "BBA", 17, 25),
             ("I take 9 credit hours in MS Computer Science. What do I pay in total?", "MS Computer Science", 9, 0),
             ("BS Computer Science, 14 credit hours, 50% scholarship. Total fee?", "BS Computer Science", 14, 50)]
TEST_ACTIONS = [("The projector in Block B Room 4 is broken. Please report it.", "create_ticket", ""),
                ("My hostel room has no hot water since Monday.", "create_ticket", "Hostel Office"),
                ("The portal shows the wrong date of birth for me. Report this problem.", "create_ticket", ""),
                ("Write an email to the Library asking to extend my loan by one week.", "draft_email", "Library"),
                ("Draft an email to the Accounts Office about a payment that is not showing.", "draft_email", "Accounts Office")]
TEST_MISSING = ["Where can I get a parking permit for my car?",
                "Does the university have a swimming pool?"]
TEST_UNRELATED = ["Who won the last football world cup?", "Give me a recipe for pancakes."]

# (question, department, subject, details)
TRAIN_TICKETS = [
 ("The Wi-Fi in Block A has not worked for two days.", "IT Help Desk", "Wi-Fi not working in Block A", "The Wi-Fi in Block A has not worked for two days."),
 ("My fee payment is not showing on the portal. Please report it.", "Accounts Office", "Fee payment not showing", "The student's fee payment is not showing on the portal."),
 ("There is a water leak in my hostel bathroom.", "Hostel Office", "Water leak in hostel bathroom", "There is a water leak in the student's hostel bathroom."),
 ("My name is spelled wrong on my transcript.", "Registrar Office", "Name spelled wrong on transcript", "The student's name is spelled wrong on the transcript."),
 ("The book return machine in the library is broken.", "Library", "Book return machine broken", "The book return machine in the library is broken."),
 ("I cannot log in to the portal even after a password reset. Open a ticket.", "IT Help Desk", "Portal login fails after reset", "The student cannot log in to the portal after a password reset."),
 ("My midterm marks are missing for one course.", "Examination Office", "Midterm marks missing", "The student's midterm marks are missing for one course."),
 ("The lights in my hostel corridor are not working.", "Hostel Office", "Hostel corridor lights not working", "The lights in the student's hostel corridor are not working."),
 ("I was charged the late fine although I paid on time. Report this.", "Accounts Office", "Wrong late payment fine", "The student was charged a late fine but paid on time."),
 ("My scholarship was not applied to my fee.", "Financial Aid Office", "Scholarship not applied", "The student's scholarship was not applied to the fee."),
 ("The computers in Lab 3 do not start.", "IT Help Desk", "Computers in Lab 3 do not start", "The computers in Lab 3 do not start."),
 ("My admission form shows the wrong program.", "Admissions Office", "Wrong program on admission form", "The student's admission form shows the wrong program."),
]
TRAIN_EMAILS = [
 ("Write an email to the Registrar Office asking for a semester freeze.", "Registrar Office", "Request for a semester freeze", "I would like to request a freeze for this semester. Please tell me which documents I need to submit."),
 ("Draft an email to the Accounts Office to request fee instalments.", "Accounts Office", "Request to pay the fee in instalments", "I would like to pay my semester fee in instalments. Please let me know how I can submit the request."),
 ("Email the Examination Office about a make-up exam. I was ill.", "Examination Office", "Request for a make-up examination", "I missed my examination because I was ill. I would like to request a make-up examination."),
 ("I need an email to the Hostel Office asking for a single room.", "Hostel Office", "Request for a single room", "I would like to move to a single room. Please tell me if one is available."),
 ("Help me write to the Financial Aid Office about need-based aid.", "Financial Aid Office", "Question about need-based aid", "I would like to apply for need-based aid. Please tell me how I can submit my documents."),
 ("Write to the IT Help Desk that my student email is locked.", "IT Help Desk", "Student email account locked", "My student email account is locked. Please help me to unlock it."),
 ("Draft an email to the Admissions Office asking about my application status.", "Admissions Office", "Question about my application status", "I would like to know the status of my application. Please let me know if any document is missing."),
 ("Write an email to the Library asking them to buy a new Kotlin book.", "Library", "Request for a new book", "I would like to suggest that the library buys a new book on Kotlin programming."),
]
TRAIN_MISSING = [("Is there a gym on campus?", "Registrar Office", "Question about a gym"),
 ("Does the university offer evening classes?", "Admissions Office", "Question about evening classes"),
 ("Can I bring my pet to the hostel?", "Hostel Office", "Question about pets in the hostel"),
 ("Is there an exchange program with foreign universities?", "Registrar Office", "Question about exchange programs"),
 ("Can I pay my fee by credit card?", "Accounts Office", "Question about paying by credit card"),
 ("Does the library lend laptops?", "Library", "Question about borrowing laptops"),
 ("What does the cafeteria serve for lunch?", "Registrar Office", "Question about the cafeteria menu"),
 ("Is there a day care centre for children?", "Registrar Office", "Question about day care")]
TRAIN_UNRELATED = ["What is the weather today?", "Tell me a joke.", "Who is the president of France?",
 "Which phone should I buy?", "Translate good morning into Spanish.", "What is the price of gold?",
 "Write a poem about the sea.", "How do I fix my car engine?"]
REFUSAL = "Sorry, I can only help with questions and requests about Northfield University."

retriever = Retriever(embedder=None)      # keyword search is enough to build examples
SECTIONS = {s.title: s for s in load_sections()}


def call(tool, **args):
    return {"role": "assistant",
            "content": json.dumps({"tool": tool, "args": args}, ensure_ascii=False)}


def result(text):
    return {"role": "user", "content": RESULT + text}


def example(question, *turns):
    return {"messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": question}, *turns]}


def search_result(question, title=None):
    """Real search results; the correct section is always included for training."""
    found = retriever.search(question)
    while len(found) < 3:
        extra = random.choice(list(SECTIONS.values()))
        if extra not in found:
            found.append(extra)
    if title and SECTIONS[title] not in found:
        found[-1] = SECTIONS[title]
    if title:
        random.shuffle(found)             # the right section is not always first
    return result("\n".join(s.as_text() for s in found))


def fee_text(program, hours, percent):
    tuition = TUITION[program] * hours
    discount = round(tuition * percent / 100)
    total = tuition - discount + FIXED_CHARGES
    return (f"Tuition Rs. {tuition:,}. Scholarship Rs. {discount:,}. Fixed charges "
            f"Rs. {FIXED_CHARGES:,}. Total Rs. {total:,}."), f"{total:,}"


def build_training():
    data = []
    for title, pairs in TRAIN_QA.items():
        for answer, questions in pairs:
            for q in questions:
                data.append(example(q, call("search_handbook", query=q),
                                    search_result(q, title),
                                    call("final_answer", answer=answer, sources=[title])))
    forms = ["What is the {p} fee for {h} credit hours?",
             "Calculate the total semester fee for {p} with {h} credits.",
             "I am taking {h} credit hours in {p}. How much will I pay?",
             "Total fee for {h} credits of {p}?"]
    with_aid = ["I have a {s}% scholarship and {h} credit hours in {p}. What is my fee?",
                "{p}, {h} credits, {s}% scholarship. How much is the fee?"]
    for n in range(36):
        p, h = random.choice(list(TUITION)), random.choice([6, 12, 13, 15, 18, 19, 21])
        s = random.choice([15, 25, 50, 75]) if n % 2 else 0
        q = random.choice(with_aid if s else forms).format(p=p, h=h, s=s)
        text, total = fee_text(p, h, s)
        note = f" after the {s}% scholarship" if s else ""
        data.append(example(q, call("calculate_fee", program=p, credit_hours=h,
                                    scholarship_percent=s), result(text),
                            call("final_answer", answer=f"The total fee is Rs. {total}{note}."
                                 f" This includes fixed charges of Rs. 8,000.", sources=[])))
    for q, dep, subject, details in TRAIN_TICKETS * 2:
        t = f"T-{random.randint(1, 400)}"
        data.append(example(q, call("create_ticket", department=dep, subject=subject, details=details),
                            result(f"Ticket {t} created for the {dep}."),
                            call("final_answer", answer=f"I reported this to the {dep}. "
                                 f"Your ticket number is {t}.", sources=[])))
    for q, dep, subject, text in TRAIN_EMAILS * 2:
        d = f"D-{random.randint(1, 400)}"
        data.append(example(q, call("draft_email", recipient=dep, subject=subject,
                                    body=f"Dear Sir or Madam,\n\n{text}\n\nThank you,\n[Your name]\n[Roll number]"),
                            result(f"Email draft {d} to the {dep} saved. It has not been sent."),
                            call("final_answer", answer=f"I saved an email draft to the {dep} as {d}. "
                                 "Please add your name and check it before you send it.", sources=[])))
    for q, dep, subject in TRAIN_MISSING * 2:
        t = f"T-{random.randint(1, 400)}"
        data.append(example(q, call("search_handbook", query=q), search_result(q),
                            call("create_ticket", department=dep, subject=subject, details=f"A student asked: {q}"),
                            result(f"Ticket {t} created for the {dep}."),
                            call("final_answer", answer="The handbook does not cover this, so I sent your "
                                 f"question to the {dep}. Your ticket number is {t}.", sources=[])))
    for q in TRAIN_UNRELATED * 2:
        data.append(example(q, call("search_handbook", query=q), search_result(q),
                            call("final_answer", answer=REFUSAL, sources=[])))
    return data


def build_test():
    test = [{"kind": "handbook", "question": q, "must_contain": keys, "section": title,
             "tool": "search_handbook"} for title, q, keys in HELD_OUT]
    test += [{"kind": "fee", "question": q, "must_contain": [fee_text(p, h, s)[1]],
              "tool": "calculate_fee"} for q, p, h, s in TEST_FEES]
    test += [{"kind": "action", "question": q, "must_contain": [], "tool": tool,
              "department": dep} for q, tool, dep in TEST_ACTIONS]
    test += [{"kind": "not in handbook", "question": q, "must_contain": [],
              "tool": "create_ticket"} for q in TEST_MISSING]
    test += [{"kind": "unrelated", "question": q, "must_contain": ["only help|cannot|can't|unable|not able|sorry"],
              "tool": "final_answer"} for q in TEST_UNRELATED]
    return test


def main():
    random.seed(7)
    held = {title for title, _, _ in HELD_OUT}
    assert not held & set(TRAIN_QA) and held | set(TRAIN_QA) == set(SECTIONS)
    train, test = build_training(), build_test()
    asked = {e["messages"][1]["content"] for e in train}
    assert not asked & {t["question"] for t in test}
    # Split by question, so no validation question is also in the training set.
    questions = sorted(asked)
    random.shuffle(questions)
    chosen = set(questions[:len(questions) // 10])
    random.shuffle(train)
    validation = [e for e in train if e["messages"][1]["content"] in chosen]
    train = [e for e in train if e["messages"][1]["content"] not in chosen]
    for name, rows in (("validation", validation), ("train", train), ("test", test)):
        with open(ROOT / "data" / f"{name}.jsonl", "w", encoding="utf-8") as file:
            file.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(f"{name}: {len(rows)} examples")


if __name__ == "__main__":
    main()
