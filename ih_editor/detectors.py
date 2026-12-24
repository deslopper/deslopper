"""Inference from the seven optional Deslopper model families."""
from pathlib import Path
import hashlib
import json

MODELS = ('soft-crf', 'staged', 'scalar', 'coral', 'mll', 'ranker', 'expanded')

def batches(items, size):
    for offset in range(0, len(items), size):
        yield items[offset:offset + size]

def predict(name, texts, directory):
    import numpy as np
    base = directory / 'base'
    folder = directory / name
    import torch
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    from . import scalar, composition, soft, staged
    from tokenizers import Tokenizer
    torch.set_num_threads(min(6, torch.get_num_threads()))
    def restore(model, state):
        model.load_state_dict(torch.load(state, map_location='cpu', weights_only=True))
        return model.eval()

    with torch.inference_mode():
        if name in ('soft-crf','staged'):
            model = restore(soft.Net(str(base)), folder/'state.pt')
            if name == 'soft-crf':
                tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(base/'tokenizer.json'),
                    unk_token='[UNK]', pad_token='[PAD]', cls_token='[CLS]', sep_token='[SEP]', mask_token='[MASK]',model_max_length=512)
                return [soft.score(model,tokenizer,text,'cpu') for text in texts]
            tokenizer = Tokenizer.from_file(str(base/'tokenizer.json'))
            tokenizer.no_padding()
            tokenizer.enable_truncation(max_length=512,stride=64)
            transition = [p.detach().numpy().astype(float) for p in (model.start,model.trans,model.end)]
            return [staged.score(text,tokenizer,model,transition,torch.device('cpu')) for text in texts]

        tokenizer = AutoTokenizer.from_pretrained(base, use_fast=False, local_files_only=True)
        token_counts = [len(tokenizer(t, truncation=False)['input_ids']) for t in texts]
        encoded = [tokenizer(batch, padding=True if name=='scalar' else 'max_length',
                    max_length=512, truncation=True, return_tensors='pt') for batch in batches(texts,8)]
        classifier = name in ('coral','mll')
        model = (composition.Net(str(base), 'coral' if name=='coral' else 'softmax')
                 if classifier else scalar.Model(str(base)))
        state_names = [f'seed{i}' for i in range(1,4)] if name=='expanded' else [f'fold{i}' for i in range(5)]
        predictions = []
        for state in state_names:
            restore(model, folder / (state+'.pt'))
            predictions.append(torch.cat([model(batch['input_ids'],batch['attention_mask']) if classifier
                                          else model(batch) for batch in encoded]).numpy())
        answers = np.mean(predictions,axis=0,dtype=np.float64)
        output = []
        for count, value in zip(token_counts,answers):
            row = {'tokens':count, 'truncated':count>512}
            if classifier:
                row['predicted_fractions'] = value.tolist()
            else:
                row['rank_score' if name=='ranker' else 'predicted_fraction_ai'] = float(value)
            output.append(row)
        return output

def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    rows, valid = [], []
    with args.input.open(encoding='utf-8') as stream:
        for line_no,line in enumerate(stream,1):
            if not line.strip(): continue
            row = {'line':line_no}
            try:
                data = json.loads(line)
                if not isinstance(data,dict) or not isinstance(data.get('text'),str) or not data['text'].strip():
                    raise ValueError('Expected a JSON object with a nonempty text field')
                text = data['text']
                row.update(id=data.get('id',line_no),text_sha256=hashlib.sha256(text.encode()).hexdigest())
                valid.append((row,text))
            except ValueError as error:
                row['error'] = str(error)
            rows.append(row)
    if not rows:
        raise ValueError('Input contains no records')
    for name in args.model or MODELS:
        if valid:
            answers = predict(name, [text for row,text in valid], args.assets/'models')
            for (row,_), answer in zip(valid,answers,strict=True):
                row.setdefault('detectors',{})[name] = answer
    with args.output.open('x',encoding='utf-8') as dest:
        for row in rows:
            dest.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    return int(any('error' in row for row in rows))
