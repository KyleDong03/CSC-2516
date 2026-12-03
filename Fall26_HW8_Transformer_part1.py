# %% [markdown]
# # Homework 8
# 
# In this homework, you will train a multi-class text classifier on a subset of [AG News](https://huggingface.co/datasets/r-three/ag_news_subset) dataset using a pre-trained BERT model. The AG News dataset consists of news articles categorized into one of four topics (0 - World, 1 - Sports, 2 - Business, 3 - Sci/Tech).
# 
# **In part 1**, you will fine-tune a BERT-style model on the AG News dataset and evaluate its performance. You can find a tutorial for loading a BERT model and fine-tuning [here](https://huggingface.co/docs/transformers/v4.46.0/en/training). For simplicity, I recommend using the [Hugging Face Transformers library](https://huggingface.co/docs/transformers/index). You're welcome to use a different framework if you prefer.
# 
# **In part 2**, instead of fine-tuning a BERT-style model directly, you will use the representations from the BERT-style model as input to a linear classifier. Does this approach perform better or worse?
# 
# For both part 1 and part 2, your goal is to achieve a test accuracy above the specified thresholds. You won’t have access to the test labels—just like in real-world applications!
# 
# **Tips about fine-tuning**
# 
# * Data preprocessing: raw text data should be tokenized before being fed to the model as batches during training.
# * Hyperparameter choices: Experiment with settings such as learning rate, warmup ratio, optimizer, number of training steps, and batch size.
# * Avoid overfitting: remember that your fine-tuned model will be evaluated on the test set!
# 
# 
# **!! IMPORTANT NOTE !!**
# 
# You are free to explore and implement the training code however you want to maximize the model performance. However, please put the code you're running under `if __name__ == '__main__':` so that the particular training step is not run when we later evaluate your final script! Otherwise you may fail the Markus tests due to timeout.
# 
# ```
# if __name__ == '__main__':
#     # your training code to fine-tune the model
#     ...
# ```

# %% [markdown]
# # Part 1 (3 points)
# 
# 

# %%
if __name__ == '__main__':
    ################# Import packages you need #################
    # !pip install datasets
    # !pip install evaluate
    # !pip install -U sentence-transformers

    from datasets import load_dataset, DatasetDict
    from transformers import AutoTokenizer
    from torch.utils.data import DataLoader
    import torch
    import numpy as np
    import pandas as pd
    import evaluate

    from sentence_transformers import SentenceTransformer
    from sklearn.linear_model import LogisticRegression
    from transformers import AutoModelForSequenceClassification
    import joblib

    torch.cuda.empty_cache()
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    ################# Import additional packages you need #################
    from torch.optim import AdamW
    from transformers import get_scheduler
    from tqdm.auto import tqdm
    #####################################################################################
    #####################################################################################


# %%
################## HELPER CODE FOR SAVING RELEVANT FILES ##################
if __name__ == '__main__':
    def in_colab():
        try:
            import google.colab
            return True
        except ImportError:
            return False

    if in_colab():
        from google.colab import drive
        drive.mount('/content/drive')
        SAVE_PATH = '/content/drive/MyDrive'
    else:
        SAVE_PATH = '.'

# %% [markdown]
# ## Part 1.a
# 
# Fine-tune [TinyBERT](https://huggingface.co/huawei-noah/TinyBERT_General_4L_312D) on AG News and evaluate the results. You can find a tutorial for loading a BERT model and fine-tuning [here](https://huggingface.co/docs/transformers/v4.46.0/en/training) (it covers both the `Trainer` API and a plain PyTorch training loop; either is fine). In that tutorial, you will need to change the dataset from `"yelp_review_full"` to the correct dataset path and the model from `"google-bert/bert-base-cased"` to `"huawei-noah/TinyBERT_General_4L_312D"`. You'll also need to modify the code since AG News is a four-class classification dataset (unlike the Yelp Reviews dataset, which is a five-class classification dataset). Hint: update `num_labels`. Yelp has a single `"text"` column, while AG News has `"title"` and `"description"` columns. Update the tokenization function (and any `remove_columns(["text"])` call) to match.
# 
# **TODO**
# * After fine-tuning the model, save model predictions on the test set to *part1_tiny_bert_model_test_prediction.csv*. The csv file should contain an "index" column, corresponding to the unique sample index, and "pred" column, the model prediction on that sample. `pred` is the integer class id (0-3), and `index` is the `index` column of the test split. Your model should achieve >= 80% on the test accuracy to receive a full mark.
# 
# ```
# index,pred
# 0,model_pred_value_0
# 1,model_pred_value_1
# 2,model_pred_value_2
# ...
# ```

# %%
######################## DO NOT MODIFY THE CODE ########################
if __name__ == '__main__':
    dataset = load_dataset('r-three/ag_news_subset')
    model = AutoModelForSequenceClassification.from_pretrained("huawei-noah/TinyBERT_General_4L_312D", num_labels=4)
    tokenizer = AutoTokenizer.from_pretrained("huawei-noah/TinyBERT_General_4L_312D")
    print(dataset["train"][100])
#########################################################################

# %% [markdown]
# **Your training code here...**

# %%
if __name__ == '__main__':
    def tokenize_dataset(tokenizer):
        return dataset.map(
            lambda x: tokenizer(x["title"], x["description"], padding="max_length", truncation=True, max_length=128),
            batched=True,
        )

    def get_input_columns(tokenized):
        return [c for c in ["input_ids", "token_type_ids", "attention_mask"] if c in tokenized["train"].column_names]

    def finetune(model, tokenized, num_epochs, lr, batch_size=32):
        columns = get_input_columns(tokenized) + ["label"]
        train_dataloader = DataLoader(tokenized["train"].with_format("torch", columns=columns), shuffle=True, batch_size=batch_size)
        eval_dataloader = DataLoader(tokenized["validation"].with_format("torch", columns=columns), batch_size=batch_size)

        optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        num_training_steps = num_epochs * len(train_dataloader)
        lr_scheduler = get_scheduler("linear", optimizer=optimizer,
                                     num_warmup_steps=int(0.1 * num_training_steps),
                                     num_training_steps=num_training_steps)

        model.to(device)
        progress_bar = tqdm(range(num_training_steps))
        for epoch in range(num_epochs):
            model.train()
            for batch in train_dataloader:
                batch = {k: v.to(device) for k, v in batch.items()}
                labels = batch.pop("label")
                outputs = model(**batch, labels=labels)
                outputs.loss.backward()
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
                progress_bar.update(1)

            metric = evaluate.load("accuracy")
            model.eval()
            for batch in eval_dataloader:
                batch = {k: v.to(device) for k, v in batch.items()}
                labels = batch.pop("label")
                with torch.no_grad():
                    logits = model(**batch).logits
                metric.add_batch(predictions=torch.argmax(logits, dim=-1), references=labels)
            print(f"Epoch {epoch + 1} validation accuracy: {metric.compute()['accuracy']:.4f}")
        return model

    def predict_test(model, tokenized, batch_size=64):
        test_dataloader = DataLoader(tokenized["test"].with_format("torch", columns=get_input_columns(tokenized)), batch_size=batch_size)
        model.eval()
        preds = []
        for batch in test_dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.no_grad():
                preds.append(torch.argmax(model(**batch).logits, dim=-1).cpu())
        return pd.DataFrame({"index": list(tokenized["test"]["index"]), "pred": torch.cat(preds).numpy()})

    tiny_bert_tokenized = tokenize_dataset(tokenizer)
    model = finetune(model, tiny_bert_tokenized, num_epochs=10, lr=0.0001)
    part1_tiny_bert_pred = predict_test(model, tiny_bert_tokenized)
    part1_tiny_bert_pred.to_csv(f"{SAVE_PATH}/part1_tiny_bert_model_test_prediction.csv", index=False)


# %% [markdown]
# If your prediction is saved in pandas dataframe, you can do something like:
# ```
# if __name__ == '__main__':
#    part1_tiny_bert_pred.to_csv(f"{SAVE_PATH}/part1_tiny_bert_model_test_prediction.csv", index=False)
# ```

# %% [markdown]
# ## Part 1.b
# 
# For this section, choose a different pre-trained BERT-style model from the [Hugging Face Model Hub](https://huggingface.co/models) and fine-tune it. There are tons of options - part of the homework is navigating the hub to find different models! I recommend picking a model that is smaller than BERT-Base (as TinyBERT is) just to make things computationally cheaper. Is the final validation accuracy higher or lower with this other model?
# 
# **TODO**
# * As in part 1.a, save model predictions on the test set to *part1_hf_bert_model_test_prediction.csv*. The csv file should contain an "index" column, corresponding to the unique sample index, and "pred" column, the model prediction on that sample. `pred` is the integer class id (0-3), and `index` is the `index` column of the test split. Your model should achieve >=80% on the test accuracy to receive a full mark.

# %%
if __name__ == '__main__':
    ############### YOUR CODE ###############
    # TODO: find a new HF BERT based model from HuggingFace and load it.
    HF_BERT_BASED_MODEL = "distilbert/distilbert-base-uncased"
    hf_model = AutoModelForSequenceClassification.from_pretrained(HF_BERT_BASED_MODEL, num_labels=4)
    hf_tokenizer = AutoTokenizer.from_pretrained(HF_BERT_BASED_MODEL)
    #########################################

# %% [markdown]
# **Your training code here...**

# %%
if __name__ == '__main__':
    hf_bert_tokenized = tokenize_dataset(hf_tokenizer)
    hf_model = finetune(hf_model, hf_bert_tokenized, num_epochs=3, lr=5e-05)
    part1_hf_bert_pred = predict_test(hf_model, hf_bert_tokenized)
    part1_hf_bert_pred.to_csv(f"{SAVE_PATH}/part1_hf_bert_model_test_prediction.csv", index=False)


# %% [markdown]
# Similarly, you can consider something like:
# 
# ```
# if __name__ == '__main__':
#    part1_hf_bert_pred.to_csv(f"{SAVE_PATH}/part1_hf_bert_model_test_prediction.csv", index=False)
# ```

# %% [markdown]
# # Part 2 (2 points)
# 
# Instead of fine-tuning the full model on a target dataset, it's also possible to use the output representations from a BERT-style model as input to a linear classifier and *only* train the classifier (leaving the rest of the pre-trained parameters fixed). You can do this easily using the [`sentence-transformers`](https://www.sbert.net/) library. Using `sentence-transformers` gives you back a fixed-length representation of a given text sequence. To achieve this, you need to
# 1. Pick a pre-trained sentence Transformer.
# 2. Load the AG News dataset and feed the text from each example into the model.
# 3. Train a linear classifier on the representations.
# 4. Evaluate performance on the validation set.
# 
# For the second step, you can learn more about how to use Hugging Face datasets [here](https://huggingface.co/docs/datasets/index). For the third and fourth step, it's possible to either do this directly in PyTorch, or collect the learned representations and use them as feature vectors to train a linear classifier in any other library (e.g. [scikit-learn](https://scikit-learn.org/stable/modules/linear_model.html)). For this homework, you will implement the second approach.
# 
# After you complete the above steps, is the accuracy on the validation set higher or lower using a fixed sentence Transformer?
# 
# **TODO**:
# * Complete the `encode_data` function: the function embeds each text sample into an output representation using the provided sentence encoder. The function is called to map a text data sample to the model representation, as shown below:
# ```
# dataset.map(lambda x: encode_data(sen_model, x), batched=True)
# ```
# * Train a Logistic Regression classifier: use sklearn.linear_model.LogisticRegression to fit the model on the encoded text data.
# * Save your trained model: After training, save the fitted logistic regression model as `sentence_encoder_classification.pkl`. Your model should achieve >=85% on the test accuracy to receive a full mark. MarkUs grades this on the held-out test set: it embeds the test data with your `SENTENCE_TRANSFORMER_MODEL` and `encode_data`, then runs your classifier on the result.

# %%
def encode_data(model, x):
    """Takes the model and a batch of examples (a dict of lists such as x['title'],
        x['description'], x['label'], since this is called with batched=True).
        Returns a dictionary consisting of "encoded_input" and "label" as keys.
        - "encoded_input" contains the embedding produced by the sentence transformer (one fixed-length vector per example).
        - "label" is the target class label for each example.
        NOTE: Please assume the dataset object is the original one loaded via
              load_dataset('r-three/ag_news_subset') for reproducibility.
              Which means if you want to create additional features to create the encoded_input,
              do so within this function.
    """
    ####################### YOUR CODE ##########################
    # TODO: encoded_input
    texts = [f"{title} {description}" for title, description in zip(x['title'], x['description'])]
    d = {'encoded_input': model.encode(texts), 'label': x['label']}
    return d
    ############################################################

# %%
########### PUT YOUR MODEL HERE ###########
SENTENCE_TRANSFORMER_MODEL = 'all-mpnet-base-v2'
###########################################

# %%
########### DO NOT CHANGE THIS CODE ###########
if __name__ == "__main__":

    sen_model = SentenceTransformer(SENTENCE_TRANSFORMER_MODEL)
    # Prepare the dataset
    tokenized_dataset = dataset.map(lambda x: encode_data(sen_model, x), batched=True)
    print(tokenized_dataset['train'][100])
    X_train = np.stack([np.array(x['encoded_input']) for x in tokenized_dataset['train']])
    X_val = np.stack([np.array(x['encoded_input']) for x in tokenized_dataset['validation']])
    y_train = np.stack([np.array(x['label']) for x in tokenized_dataset['train']])
    y_val = np.stack([np.array(x['label']) for x in tokenized_dataset['validation']])

    print(X_train.shape)
    print(X_val.shape)
    print(y_train.shape)
    print(y_val.shape)


# %%
########### COMPLETE THE FOLLOWING LOGISTIC REGRESSION CODE ###########
if __name__ == "__main__":
    classifier = LogisticRegression(max_iter=1000)
    # Your logistic regression training code here
    classifier.fit(X_train, y_train)
    print("Validation accuracy:", classifier.score(X_val, y_val))


# %%
######################## TO SUBMIT ########################
if __name__ == "__main__":
    joblib.dump(classifier, f"{SAVE_PATH}/sentence_encoder_classification.pkl")
    # test if it loads as expected
    # loaded_model = joblib.load(f"{SAVE_PATH}/sentence_encoder_classification.pkl")
