import json
from argparse import ArgumentParser
from contextlib import redirect_stdout
from io import StringIO
from itertools import product
from pathlib import Path
from textwrap import dedent

folder = Path(__file__).parent
repo = folder.parent.parent
data = repo/'docs/data'
parser = ArgumentParser(description='Ders anlatımı örneklerini hesaplayıp siteye aktar.')
parser.add_argument('--through', type=int, choices=range(1, 25), default=24, metavar='ÜNİTE')
args = parser.parse_args()
lessons = json.loads((data/'lessons.json').read_text())
walkthroughs = {}

def walk(id, title, intro, params, code, insight, pitfall, engine='python'):
    assert id in lessons and id not in walkthroughs
    content = []
    combinations = []
    for name, values, description in params:
        raw_values = [v[1] if isinstance(v, tuple) else v for v in values]
        labels = [v[0] if isinstance(v, tuple) else str(v) for v in values]
        content.append(dict(name=name, description=description, options=[
            dict(label=label, python=repr(value)) for label, value in zip(labels, raw_values)
        ]))
        combinations.append(raw_values)
    script = dedent(code).strip()
    cases = {}
    step_counts = []
    for indices in product(*(range(len(values)) for values in combinations)):
        trace = []
        def step(title, explain, value):
            trace.append(dict(title=title, explain=explain, value=value))
        namespace = dict(step=step)
        namespace.update({argument['name']: values[i] for argument, values, i in zip(content, combinations, indices)})
        exec(compile(script, f'lesson {id}, case {indices}', 'exec'), namespace)
        assert len(trace) >= 2, (id, indices)
        step_counts.append(len(trace))
        cases['/'.join(map(str, indices))] = trace
    walkthroughs[id] = dict(title=title, intro=intro, controls=content, script=script,
                            cases=cases, insight=insight, pitfall=pitfall, engine=engine)

def reading(id, sections):
    rows = []
    for section in dedent(sections).strip().split('\n---\n'):
        heading, body = section.split('\n', 1)
        rows.append(dict(heading=heading, body=body.strip()))
    walkthroughs[id]['reading'] = rows

def show(id, title, source, explanation):
    code = dedent(source).strip()
    with redirect_stdout(StringIO()) as out:
        exec(compile(code, f'additional example {id}: {title}', 'exec'), {})
    walkthroughs[id].setdefault('examples', []).append(
        dict(title=title, code=code, output=out.getvalue().strip(), explanation=explanation)
    )

for path in sorted(folder.glob('stage*.py')):
    exec(compile(path.read_text(), str(path), 'exec'))
for path in sorted(folder.glob('reading*.py')):
    exec(compile(path.read_text(), str(path), 'exec'))
expected = [id for id in lessons if int(id.split('.')[0]) <= args.through]
for id in expected:
    assert walkthroughs.get(id, {}).get('reading'), f'{id} için anlatım eksik.'
ordered = {id: walkthroughs[id] for id in expected}
entries = (f'  "{id}": ' + json.dumps(example, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
           for id, example in ordered.items())
(data/'walkthroughs.json').write_text('{\n' + ',\n'.join(entries) + '\n}\n', encoding='utf-8')
print(f'{len(ordered)} ders, {sum(len(x["cases"]) for x in ordered.values())} hesaplanan örnek.')
