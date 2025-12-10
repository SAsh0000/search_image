import os
import pandas as pd
import numpy as np
import torch
from tqdm import tqdm
from datasets import load_dataset
import open_clip


class cfg:
    gpu_id = '5'
    model_name = 'ViT-L-14-quickgelu'
    pretrain = 'dfn2b'
    feature_file = 'features_quickgelu.csv'
    dataset_path = './local_stanford_dogs_dataset'

def extract_features_compact_batch(dataset, split_name='test', csv_filename='image_features_compact.csv', batch_size=32):
    """
    バッチ処理でコンパクトな形式で特徴量を保存
    """
    all_features = []
    metadata = []
    
    dataset_split = dataset[split_name]
    total_images = len(dataset_split)
    print(f"Processing {total_images} images in batches of {batch_size}...")
    
    for batch_start in tqdm(range(0, total_images, batch_size)):
        batch_end = min(batch_start + batch_size, total_images)
        batch_indices = range(batch_start, batch_end)
        
        # バッチで画像を処理
        batch_images = []
        for idx in batch_indices:
            sample_image = dataset_split[idx]["image"]
            processed_image = preprocess(sample_image)
            batch_images.append(processed_image)
            
            metadata.append({
                'label': split_name,
                'index': idx
            })
        
        # バッチテンソルを作成
        batch_tensor = torch.stack(batch_images).to(device)
        
        with torch.no_grad():
            with torch.autocast("cuda"):
                image_features = model.encode_image(batch_tensor)
            image_features /= image_features.norm(dim=-1, keepdim=True)
            
        # CPU に移動してリストに追加
        all_features.append(image_features.cpu().numpy())
    
    # 特徴量を結合
    features_array = np.vstack(all_features)
    
    # メタデータのDataFrame
    meta_df = pd.DataFrame(metadata)
    
    # 特徴量のDataFrame
    feature_columns = [f'f_{i:04d}' for i in range(features_array.shape[1])]
    features_df = pd.DataFrame(features_array, columns=feature_columns)
    
    # 結合
    final_df = pd.concat([meta_df, features_df], axis=1)
    
    # 保存
    final_df.to_csv(csv_filename, index=False)
    print(f"Compact features saved to {csv_filename}")
    print(f"Shape: {final_df.shape}")
    
    return final_df

# 複数のCSVファイルを一つにまとめる
def merge_csv_files(csv_files, output_filename='features.csv'):
    """
    複数のCSVファイルを一つにまとめる
    """
    if not csv_files:
        print("No CSV files found to merge")
        return None
    
    print(f"Found {len(csv_files)} CSV files to merge:")
    for file in csv_files:
        print(f"  - {file}")
    
    merged_dfs = []
    
    for csv_file in csv_files:
        print(f"Loading {csv_file}...")
        df = pd.read_csv(csv_file)
        print(f"  Shape: {df.shape}")
        merged_dfs.append(df)
    
    # 全てのDataFrameを結合
    print("Merging DataFrames...")
    final_df = pd.concat(merged_dfs, ignore_index=True)
    
    # 保存
    final_df.to_csv(output_filename, index=False)
    print(f"Merged CSV saved to {output_filename}")
    print(f"Final shape: {final_df.shape}")
    
    return final_df

# main function
if __name__ == "__main__":
    device = torch.device(f'cuda:{cfg.gpu_id}' if torch.cuda.is_available() else 'cpu')

    model, _, preprocess = open_clip.create_model_and_transforms(cfg.model_name, pretrained=cfg.pretrain)
    model.eval()
    model = model.to(device)  # モデルをGPUに移動
    tokenizer = open_clip.get_tokenizer(cfg.model_name)

    ds = load_dataset('maurice-fp/stanford-dogs')
    extract_features_compact_batch(ds, split_name='test', csv_filename='test_features_compact.csv', batch_size=32)

    csv_files = [f for f in os.listdir('.') if f.endswith('.csv')]
    print("Available CSV files:", csv_files)

    # CSVファイルをリストアップ
    csv_files = [f for f in os.listdir('.') if f.endswith('.csv')]
    print("Available CSV files:", csv_files)

    # マージを実行
    merged_df = merge_csv_files(csv_files, 'features.csv')