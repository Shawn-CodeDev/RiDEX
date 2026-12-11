import argparse
from pathlib import Path
from ridex_flux.runtime import require_compute, write_json
from ridex_flux.records import save_records


def prepare(train, validation, output):
    output = Path(output)
    prepared = {}
    for name, source in [('train', train), ('validation', validation)]:
        source = Path(source)
        rows = [{'id': f'hpsv2:{name}:{index:05d}', 'prompt': prompt.strip()}
                for index, prompt in enumerate(source.read_text().splitlines()) if prompt.strip()]
        if not rows:
            raise ValueError(f'Empty split: {source}')
        prepared[name] = rows
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in prepared.items():
        save_records(output / f'{name}.jsonl', rows)
    write_json(output / 'manifest.json', {
        'reward': 'hpsv2', 'format': 'one prompt per line',
        'splits': {name: {'count': len(rows), 'source': str(source)}
                   for name, source, rows in [('train', train, prepared['train']),
                                              ('validation', validation, prepared['validation'])]}})


def main():
    parser = argparse.ArgumentParser(description='Convert existing PickScore/HPS prompt text splits to JSONL.')
    parser.add_argument('--train', required=True)
    parser.add_argument('--validation', required=True)
    parser.add_argument('--output', default='data/hpsv2')
    args = parser.parse_args()
    require_compute()
    prepare(args.train, args.validation, args.output)


if __name__ == '__main__':
    main()
