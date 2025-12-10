import os
import torch
from PIL import Image
import matplotlib.pyplot as plt
import japanize_matplotlib
import open_clip
from datasets import load_dataset, load_from_disk
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.metrics.pairwise import cosine_similarity
import transformers

class cfg:
    gpu_id = '5'
    model_name = 'ViT-L-14-quickgelu'
    pretrain = 'dfn2b'
    feature_file = 'features_quickgelu.csv'
    dataset_path = './local_stanford_dogs_dataset'
    fav_dir = './fav_imgs'
    ref_img_path = './ref.jpg'

    prompt = 'cool'

    alpha = 0.3
    beta = 0.4
    gamma = 0.3

os.environ["CUDA_VISIBLE_DEVICES"] = cfg.gpu_id
device = "cuda" if torch.cuda.is_available() else "cpu"

model, _, preprocess = open_clip.create_model_and_transforms(cfg.model_name, pretrained=cfg.pretrain)
model.eval()
model = model.to(device)  # モデルをGPUに移動
tokenizer = open_clip.get_tokenizer(cfg.model_name)

ds = load_from_disk(cfg.dataset_path)

def encode_favorite_images(fav_dir):
    """
    好みの画像フォルダから画像を読み込み、特徴量を抽出
    """
    image_features = []
    image_paths = []
    
    # 対応する画像フォーマット
    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp')
    
    for filename in os.listdir(fav_dir):
        if filename.lower().endswith(valid_extensions):
            image_path = os.path.join(fav_dir, filename)
            try:
                # 画像を読み込み
                image = Image.open(image_path).convert('RGB')
                image_tensor = preprocess(image).unsqueeze(0).to(device)
                
                # 特徴量を抽出
                with torch.no_grad():
                    with torch.autocast("cuda"):
                        features = model.encode_image(image_tensor)
                    features /= features.norm(dim=-1, keepdim=True)
                
                image_features.append(features.cpu().numpy())
                image_paths.append(image_path)
                
            except Exception as e:
                print(f"Error processing {image_path}: {e}")
    

    return np.vstack(image_features), image_paths

def encode_reference_image(image_path):
    """
    参考画像の特徴量を抽出
    """ 
    try:
        image = Image.open(image_path).convert('RGB')
        image_tensor = preprocess(image).unsqueeze(0).to(device)
        
        with torch.no_grad():
            with torch.autocast("cuda"):
                features = model.encode_image(image_tensor)
            features /= features.norm(dim=-1, keepdim=True)
        
        print(f"Encoded reference image: {image_path}")
        return features.cpu().numpy()
    
    except Exception as e:
        print(f"Error processing reference image {image_path}: {e}")
        return None
    
def composite_image_search(csv_filename, fav_dir, ref_img_path, prompt_text, 
                          alpha=0.3, beta=0.3, gamma=0.3, top_k=5):
    """
    複合スコアリングによる画像検索
    
    score = α⋅(1/n)⋅Σcos(v_i, v_db) + β⋅cos(v_image, v_db) + γ⋅cos(v_prompt, v_db)
    
    Parameters:
    - csv_filename: データベースの特徴量CSVファイル
    - fav_dir: 好みの画像フォルダ
    - ref_img_path: 参考画像のパス
    - prompt_text: 雰囲気のプロンプト
    - alpha, beta, gamma: ハイパーパラメータ
    - top_k: 上位何件を表示するか
    """
    
    print("=== Composite Image Search System ===")
    print(f"Database: {csv_filename}")
    print(f"Favorite images folder: {fav_dir}")
    print(f"Reference image: {ref_img_path}")
    print(f"Prompt: '{prompt_text}'")
    print(f"Hyperparameters: α={alpha}, β={beta}, γ={gamma}")
    print("=" * 50)
    
    # CSVファイルを読み込み
    df = pd.read_csv(csv_filename)
    
    # データベースの特徴量を取得
    feature_columns = [col for col in df.columns if col.startswith('f_')]
    db_features = df[feature_columns].values
    
    # ① 好みの画像フォルダの特徴量を取得
    fav_features, fav_paths = encode_favorite_images(fav_dir)
    
    # ② 参考画像の特徴量を取得
    ref_features = encode_reference_image(ref_img_path)
    
    # ③ プロンプトの特徴量を取得
    text_tokens = tokenizer([prompt_text]).to(device)
    with torch.no_grad():
        with torch.autocast("cuda"):
            prompt_features = model.encode_text(text_tokens)
        prompt_features /= prompt_features.norm(dim=-1, keepdim=True)
    prompt_features_np = prompt_features.cpu().numpy()
    print(f"Encoded prompt: '{prompt_text}'")
    
    # ④ 複合スコアを計算
    scores = []
    
    for i, db_feature in enumerate(db_features):
        db_feature = db_feature.reshape(1, -1)
        
        # 好みの画像との平均コサイン類似度
        fav_score = 0.0
        if fav_features is not None:
            fav_similarities = cosine_similarity(fav_features, db_feature).flatten()
            fav_score = np.mean(fav_similarities)
        
        # 参考画像とのコサイン類似度
        ref_score = 0.0
        if ref_features is not None:
            ref_score = cosine_similarity(ref_features, db_feature)[0, 0]
        
        # プロンプトとのコサイン類似度
        prompt_score = cosine_similarity(prompt_features_np, db_feature)[0, 0]
        
        # 複合スコアを計算
        composite_score = (alpha * fav_score + 
                          beta * ref_score + 
                          gamma * prompt_score)
        
        scores.append(composite_score)
    
    # 上位top_k件を取得
    top_indices = np.argsort(scores)[::-1][:top_k]
    
    results = []
    print(f"\n=== Top {top_k} Results ===")
    for i, idx in enumerate(top_indices):
        score = scores[idx]
        image_index = df.iloc[idx]['index']
        image_label = df.iloc[idx]['label']
        
        results.append({
            'rank': i + 1,
            'label': image_label,
            'image_index': int(image_index),
            'composite_score': score
        })
        
        print(f"Rank {i+1}: Image index {image_index}, Label: {image_label}, Score: {score:.4f}")
    
    return results

def display_composite_results(results, title="Composite Scoring Results"):
    """
    複合スコアリングの結果を表示
    """
    top_k = len(results)
    fig, axes = plt.subplots(1, top_k, figsize=(4*top_k, 4))
    
    if top_k == 1:
        axes = [axes]
    
    for i, result in enumerate(results):
        image_index = result['image_index']
        image_label = result['label']
        score = result['composite_score']
        
        # データセットから画像を取得
        sample_image = ds[image_label][image_index]["image"]
        
        axes[i].imshow(sample_image)
        axes[i].set_title(f"Rank {i+1}\nIndex: {image_index}\nScore: {score:.4f}")
        axes[i].axis('off')
    
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.show()

def run_composite_search(csv_filename, fav_dir, ref_img_path, prompt_text, 
                        alpha=0.3, beta=0.3, gamma=0.3, top_k=5):
    """
    複合スコアリングによる画像検索と表示の統合関数
    """
    # 複合スコアを計算
    results = composite_image_search(
        csv_filename, fav_dir, ref_img_path, prompt_text,
        alpha, beta, gamma, top_k
    )
    
    if results:
        # 結果を表示
        print(f"\n=== Displaying Top {top_k} Results ===")
        display_composite_results(results, 
                                f"Composite Search: {prompt_text}")
        
        return results
    
# 複合スコアリングシステムの実行
print("=== New Composite Scoring System ===")
composite_results = run_composite_search(
    csv_filename=cfg.feature_file,
    fav_dir=cfg.fav_dir,
    ref_img_path=cfg.ref_img_path,
    prompt_text='a photo of ' + cfg.prompt + ' dog',
    alpha=cfg.alpha,
    beta=cfg.beta,
    gamma=cfg.gamma,
    top_k=5
)