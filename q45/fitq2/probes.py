"""Small local regression set, independent of the model-card KL evaluation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import re
from urllib.request import Request, urlopen

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('base')
parser.add_argument("--clients",type=int,choices=(1,8),default=8)
args = parser.parse_args()
cases = [
    ('math', 'Compute 63 times 17.', 1071),
    ('math', 'How many minutes elapse from 09:48 to 12:06 on the same day?', 138),
    ('math', 'What is the smallest positive integer multiple of both 12 and 18?', 36),
    ('math', 'A rectangle has perimeter 46 and width 7. What is its area?', 112),
    ('math', 'What is the remainder of 973 divided by 17?', 4),
    ('math', 'Increase 480 by 12.5 percent. What is the new amount?', 540),
    ('math', 'At 45 miles per hour, how many miles in 2 hours and 40 minutes?', 120),
    ('math', 'If 3x + 14 = 74, what is x?', 20),
    ('python', 'sum(x*x for x in range(8) if x % 2)', 84),
    ('python', 'len(set("abracadabra"))', 5),
    ('python', 'sum([2,5,7,11,13,17][1::2])', 33),
    ('python', '(0b101011 ^ 0b001101) & 0xff', 38),
    ('python', 'len([(a,b) for a in range(5) for b in range(a)])', 10),
    ('python', 'int("2a",16) + int("101",2)', 47),
    ('python', 'sum(range(15, 2, -3))', 45),
    ('python', 'sum(map(len, {"hi":"blue", "sky":"ok"}))', 5),
    ('logic', 'In the order 9, 27, 3, 18, 33, which number is immediately after 3?', 18),
    ('logic', 'There are 6 boxes. All except two contain keys. How many boxes contain keys?', 4),
    ('logic', 'On a 24-hour clock, what hour is it 10 hours after 19:00?', 5),
    ('logic', 'With A=1, B=2 through Z=26, what number represents the final letter of FROG?', 7),
    ('logic', 'A is older than B. B is older than C. C is 9 and B is twice the age of C. How old is B?', 18),
    ('logic', 'How many unique ordered pairs can be made from two distinct members of a four-person team?', 12),
    ('logic', 'A book has pages numbered 1 through 25. How many page numbers contain the digit 2?', 8),
    ('logic', 'What number is next in 3, 7, 15, 31, 63, assuming the same doubling plus one rule?', 127),
]


def evaluate(case):
    category, question, expected = case
    if category == 'python':
        question = 'Evaluate this Python 3 expression: ' + question
    content = question + ' Reply with only the integer, in base 10.'
    body = dict(model='NemoChonk-Flash-422B-A24B-Preview', temperature=0,
                enable_thinking=False, max_tokens=64, messages=[dict(role='user', content=content)])
    req = Request(args.base+'/v1/chat/completions', data=json.dumps(body).encode(),
                  headers={'Content-Type':'application/json'})
    with urlopen(req, timeout=180) as res:
        data = json.load(res)
    result = data['choices'][0]['message']['content'].strip()
    ok = bool(re.fullmatch(r'-?[0-9]+', result)) and int(result) == expected
    return dict(task=question, category=category, expected=expected, answer=result, correct=ok)


with ThreadPoolExecutor(max_workers=args.clients) as executor:
    for i in range(0,len(cases),8):
        for result in executor.map(evaluate, cases[i:i+8]):
            print(json.dumps(result),flush=True)
