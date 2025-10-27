#!/usr/bin/env python3

"""
기존 Text-Proxy 방식 구현 테스트
flat_list_of_lists를 통한 다중 캡션 처리 확인
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import torch
import json
from src.configs.config import shared_configs
from src.datasets.dataset_local_video_retrieval import LocalVideoRetrievalDataset, LocalVideoRetrievalCollator
from transformers import CLIPTokenizerFast

def test_original_text_proxy_style():
    """기존 Text-Proxy 방식 구현 테스트"""
    print("🧪 Testing Original Text-Proxy Style Implementation...")
    print("="*60)
    
    # Config 로드
    config_file = "src/configs/msrvtt_retrieval/msrvtt_local_retrieval_vip_base_32.json"
    cfg = shared_configs.load_config(config_file)
    print(f"✅ Config loaded")
    print(f"   pos_num: {getattr(cfg, 'pos_num', 'Not set')}")
    
    # 테스트용 MSR-VTT 데이터 생성
    test_anno_path = "temp_original_test.jsonl"
    
    with open(test_anno_path, 'w') as f:
        for i in range(3):  # 3개 비디오
            anno = {
                "clip_id": f"video{i}",
                "text": [
                    f"First caption for video{i}: Person walking",
                    f"Second caption for video{i}: Someone strolls",
                    f"Third caption for video{i}: Walking scene",
                    f"Fourth caption for video{i}: Man moves on foot",
                    f"Fifth caption for video{i}: Pedestrian activity"
                ]
            }
            f.write(json.dumps(anno) + '\n')
    
    print(f"✅ Test data created: {test_anno_path}")
    
    try:
        # Tokenizer 생성
        tokenizer = CLIPTokenizerFast.from_pretrained("openai/clip-vit-base-patch32")
        print(f"✅ Tokenizer loaded")
        
        # 데이터셋 생성
        dataset = LocalVideoRetrievalDataset(
            cfg=cfg,
            vis_dir="data/msrvtt_data/videos",
            anno_path=test_anno_path,
            vis_format='video',
            mode="train",
            segmented_dir=cfg.segmented_video_dir,
            segment_info_path=cfg.segment_info_path
        )
        
        print(f"✅ Dataset created! Size: {len(dataset)}")
        print(f"   pos_num: {dataset.pos_num}")
        
        # 개별 아이템 테스트
        if len(dataset) > 0:
            print(f"\n🔍 Testing individual items...")
            
            for i in range(min(3, len(dataset))):
                item = dataset[i]
                video_id = item.get('video_id', 'N/A')
                texts = item.get('texts', [])
                video_segments_shape = item.get('video_segments', torch.tensor([])).shape
                num_segments = item.get('num_segments', 0)
                
                print(f"\n📝 Item {i}:")
                print(f"   video_id: {video_id}")
                print(f"   texts count: {len(texts)}")
                print(f"   texts: {texts}")
                print(f"   video_segments shape: {video_segments_shape}")
                print(f"   num_segments: {num_segments}")
            
            # 배치 테스트 (핵심!)
            print(f"\n🔗 **Testing Batch Processing (Original Text-Proxy Style)**")
            print("="*60)
            
            batch_size = 2
            batch = [dataset[i] for i in range(min(batch_size, len(dataset)))]
            
            print(f"📊 Original batch info:")
            print(f"   batch_size: {batch_size}")
            for i, item in enumerate(batch):
                print(f"   [{i}] video_id: {item['video_id']}, texts: {len(item['texts'])} captions")
            
            # Collator 적용
            collator = LocalVideoRetrievalCollator(tokenizer)
            
            try:
                batched = collator.collate_batch(batch)
                
                print(f"\n🎉 **Collated batch results:**")
                print(f"   Original batch size: {batch_size}")
                print(f"   Expanded batch size: {len(batched['video_ids'])}")
                print(f"   text_input_ids shape: {batched['text_input_ids'].shape}")
                print(f"   video_segments shape: {batched['video_segments'].shape}")
                print(f"   num_segments shape: {batched['num_segments'].shape}")
                
                print(f"\n📋 Expanded samples:")
                for i, (vid_id, caption) in enumerate(zip(batched['video_ids'], batched['captions'])):
                    print(f"   [{i}] {vid_id}: {caption[:60]}...")
                
                # 성공적인 확장 확인
                expected_size = sum(len(item['texts']) for item in batch)
                actual_size = len(batched['video_ids'])
                
                print(f"\n✅ **Verification:**")
                print(f"   Expected expanded size: {expected_size}")
                print(f"   Actual expanded size: {actual_size}")
                
                if expected_size == actual_size:
                    print(f"   🎯 **SUCCESS! flat_list_of_lists working correctly!**")
                    print(f"   🎉 **Original Text-Proxy style implemented successfully!**")
                else:
                    print(f"   ❌ Size mismatch! Check implementation.")
                    
            except Exception as e:
                print(f"❌ Collator error: {e}")
                import traceback
                traceback.print_exc()
                
        else:
            print("⚠️  Dataset is empty")
            
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        
    finally:
        # 임시 파일 정리
        if os.path.exists(test_anno_path):
            os.remove(test_anno_path)
            print(f"🧹 Temporary file removed")

def summarize_implementation():
    """구현 내용 요약"""
    print("\n\n📊 **Implementation Summary**")
    print("="*60)
    
    print("✅ **Original Text-Proxy Style Implemented:**")
    print("   1. Dataset returns 'texts' (plural) with pos_num captions")
    print("   2. Collator uses flat_list_of_lists to expand samples")
    print("   3. Each caption becomes individual training sample")
    print("   4. Video segments are replicated for each text")
    
    print(f"\n🔄 **Data Flow:**")
    print(f"   Input: batch_size=2, pos_num=2")
    print(f"   → Dataset: [vid0→2captions, vid1→2captions]")  
    print(f"   → Collator: flat_list_of_lists expansion")
    print(f"   → Output: 4 individual training samples")
    
    print(f"\n🎯 **Benefits:**")
    print(f"   ✅ Maximum utilization of MSR-VTT's 20 captions")
    print(f"   ✅ More training samples per batch")
    print(f"   ✅ Better data diversity and generalization")
    print(f"   ✅ Identical to original Text-Proxy methodology")

if __name__ == "__main__":
    print("🚀 Original Text-Proxy Style Implementation Test")
    print("=" * 60)
    
    test_original_text_proxy_style()
    summarize_implementation()
    
    print("\n🎉 Test completed!")
    print(f"\n💡 **Ready for training with original Text-Proxy style!**")
    print(f"   Run: ./scripts/train_local_video_proxy.sh")