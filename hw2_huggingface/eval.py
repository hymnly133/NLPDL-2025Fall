# hw2_huggingface/eval.py

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from nltk.translate.bleu_score import sentence_bleu
from rouge import Rouge
from bert_score import score as bert_score_func
from tqdm import tqdm
def inference(model, tokenizer, inputs, max_length=512):
    '''使用模型生成预测结果'''
    model.eval()
    device = next(model.parameters()).device
    predictions = []
    with torch.no_grad():
        for input_text in tqdm(inputs):
            input_ids = tokenizer.encode(input_text, return_tensors="pt", truncation=True).to(device)
            output_ids = model.generate(
                input_ids,
                max_new_tokens=max_length,
                num_beams=4,
                early_stopping=True,
                pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
            )
            # 移除输入部分，只保留生成的内容
            generated_text = tokenizer.decode(output_ids[0][input_ids.shape[1]:], skip_special_tokens=True)
            predictions.append(generated_text)
    return predictions


def compute_bleu(references, candidates):
    '''计算平均BLEU分数'''
    bleu_scores = []
    for ref, cand in zip(references, candidates):
        # 处理空字符串
        ref_tokens = ref.split() if ref.strip() else []
        cand_tokens = cand.split() if cand.strip() else []
        if not ref_tokens or not cand_tokens:
            # 如果参考或候选为空，BLEU分数为0
            score = 0.0
        else:
            score = sentence_bleu([ref_tokens], cand_tokens)
        bleu_scores.append(score)
    bleu_score = sum(bleu_scores) / len(bleu_scores) if bleu_scores else 0.0
    return bleu_score


def compute_rouge(references, candidates):
    '''计算平均ROUGE-L分数'''
    # 处理空字符串：将空候选文本替换为空格，避免ROUGE计算错误
    processed_candidates = [cand if cand.strip() else " " for cand in candidates]
    processed_references = [ref if ref.strip() else " " for ref in references]
    
    rouge = Rouge()
    scores = rouge.get_scores(processed_candidates, processed_references, avg=True)
    rouge_l_score = scores['rouge-l']['f']
    return rouge_l_score


def compute_bertscore(references, candidates, model="facebook/bart-large"):
    '''计算平均BERTScore-F1分数'''
    # 处理空字符串：将空文本替换为空格
    processed_candidates = [cand if cand.strip() else " " for cand in candidates]
    processed_references = [ref if ref.strip() else " " for ref in references]
    
    P, R, F1 = bert_score_func(
        processed_candidates,
        processed_references,
        model_type=model,
        lang='en',
        verbose=False,
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )
    bertscore = F1.mean().item()
    return bertscore


def evaluate_model(model_name, dataset_name, split="test"):
    '''在指定数据集上评估模型'''

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)
    model.eval()

    dataset = load_dataset(dataset_name, split=split)
    # samsum数据集使用'dialogue'作为输入，'summary'作为参考
    if 'dialogue' in dataset.column_names:
        inputs = dataset["dialogue"]
        references = dataset["summary"]
    elif 'text' in dataset.column_names:
        inputs = dataset["text"]
        references = dataset["summary"] if "summary" in dataset.column_names else None
    else:
        raise ValueError(f"Dataset {dataset_name} does not have expected columns. Available: {dataset.column_names}")

    candidates = inference(model, tokenizer, inputs)

    bleu = compute_bleu(references, candidates)
    rouge_l = compute_rouge(references, candidates)
    bertscore = compute_bertscore(references, candidates)

    return {"BLEU": bleu, "ROUGE-L": rouge_l, "BERTScore": bertscore}


if __name__ == "__main__":
    model_name = "your-model-name"
    dataset_name = "your-dataset-name"

    results = evaluate_model(model_name, dataset_name)
    print("Evaluation Results:", results)
