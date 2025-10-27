"""
Enhanced video preprocessing: Compression + Scene Detection + Segmentation
Based on the original compress_video.py from CLIP4Clip

Usage:
python preprocess/compress_and_segment_video.py \
    --input_root ./data/msrvtt_data/raw_videos \
    --output_root ./data/msrvtt_data/processed_videos \
    --segment_videos \
    --scene_method auto
"""

import os
import argparse
import ffmpeg
import subprocess
import time
import multiprocessing
from multiprocessing import Pool
import shutil
import json
import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional

try:
    from psutil import cpu_count
except:
    from multiprocessing import cpu_count

# Import scene detection modules
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

try:
    from src.utils.enhanced_scene_detection import HybridSceneDetector, create_scene_detector
    SCENE_DETECTION_AVAILABLE = True
except ImportError:
    print("Warning: Scene detection modules not available. Only compression will be performed.")
    SCENE_DETECTION_AVAILABLE = False


class VideoProcessor:
    """통합 비디오 처리기: 압축 + 장면감지 + 분할"""
    
    def __init__(self, output_root: str, segment_videos: bool = True, 
                 scene_method: str = 'auto', scene_threshold: float = 30.0,
                 min_scene_len: float = 1.0, target_fps: int = 3):
        self.output_root = output_root
        self.segment_videos = segment_videos
        self.scene_method = scene_method
        self.scene_threshold = scene_threshold
        self.min_scene_len = min_scene_len
        self.target_fps = target_fps
        
        # 장면 감지기 초기화
        if segment_videos and SCENE_DETECTION_AVAILABLE:
            self.scene_detector = create_scene_detector(
                method=scene_method,
                threshold=scene_threshold,
                min_scene_len=min_scene_len
            )
        else:
            self.scene_detector = None
    
    def process_single_video(self, paras):
        """단일 비디오 처리: 압축 + 장면감지 + 분할"""
        input_video_path, video_id = paras
        
        try:
            # 1. 기본 압축된 비디오 생성
            compressed_path = self._compress_video(input_video_path, video_id)
            
            if not compressed_path or not os.path.exists(compressed_path):
                print(f"Failed to compress: {input_video_path}")
                return None
            
            # 2. 장면 감지 및 분할 (옵션)
            if self.segment_videos and self.scene_detector:
                segments_info = self._detect_and_segment(compressed_path, video_id)
                return {
                    'video_id': video_id,
                    'compressed_path': compressed_path,
                    'segments': segments_info,
                    'status': 'success'
                }
            else:
                return {
                    'video_id': video_id,
                    'compressed_path': compressed_path,
                    'segments': [],
                    'status': 'compressed_only'
                }
                
        except Exception as e:
            print(f"Error processing {input_video_path}: {str(e)}")
            return {
                'video_id': video_id,
                'error': str(e),
                'status': 'failed'
            }
    
    def _compress_video(self, input_video_path: str, video_id: str) -> Optional[str]:
        """비디오 압축 (기존 로직 유지)"""
        
        # 압축된 비디오 저장 경로
        compressed_dir = os.path.join(self.output_root, 'compressed')
        os.makedirs(compressed_dir, exist_ok=True)
        
        compressed_path = os.path.join(compressed_dir, f"{video_id}.mp4")
        
        # 이미 압축된 파일이 있으면 스킵
        if os.path.exists(compressed_path) and os.path.getsize(compressed_path) > 0:
            return compressed_path
        
        try:
            command = [
                'ffmpeg',
                '-y',  # 덮어쓰기
                '-i', input_video_path,
                '-filter:v',
                'scale=\'if(gt(a,1),trunc(oh*a/2)*2,224)\':\'if(gt(a,1),224,trunc(ow*a/2)*2)\'',  # 224로 스케일
                '-map', '0:v',
                '-r', str(self.target_fps),  # FPS 설정
                compressed_path,
            ]
            
            process = subprocess.Popen(command, stdin=subprocess.PIPE, 
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            out, err = process.communicate()
            
            if process.returncode == 0 and os.path.exists(compressed_path):
                return compressed_path
            else:
                print(f"FFmpeg error for {input_video_path}: {err.decode()}")
                return None
                
        except Exception as e:
            print(f"Compression failed for {input_video_path}: {str(e)}")
            return None
    
    def _detect_and_segment(self, compressed_path: str, video_id: str) -> List[Dict]:
        """장면 감지 및 분할"""
        
        if not self.scene_detector:
            return []
        
        try:
            # 1. 장면 감지
            scenes = self.scene_detector.detect_scenes(compressed_path)
            
            if not scenes:
                print(f"No scenes detected for {video_id}")
                return []
            
            # 2. 분할된 비디오 저장 디렉토리
            segments_dir = os.path.join(self.output_root, 'segments', video_id)
            os.makedirs(segments_dir, exist_ok=True)
            
            # 3. 각 장면별로 비디오 분할
            segments_info = []
            
            for i, (start_time, end_time) in enumerate(scenes):
                segment_id = f"{video_id}_{i+1:03d}"
                segment_path = os.path.join(segments_dir, f"{segment_id}.mp4")
                
                # 분할 실행
                if self._extract_segment(compressed_path, segment_path, start_time, end_time):
                    segments_info.append({
                        'segment_id': segment_id,
                        'start_time': start_time,
                        'end_time': end_time,
                        'duration': end_time - start_time,
                        'path': segment_path,
                        'original_video': video_id
                    })
                else:
                    print(f"Failed to extract segment {segment_id}")
            
            print(f"Successfully segmented {video_id} into {len(segments_info)} parts")
            return segments_info
            
        except Exception as e:
            print(f"Scene detection/segmentation failed for {video_id}: {str(e)}")
            return []
    
    def _extract_segment(self, input_path: str, output_path: str, 
                        start_time: float, end_time: float) -> bool:
        """비디오 구간 추출"""
        
        # 이미 추출된 파일이 있으면 스킵
        if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
            return True
        
        try:
            command = [
                'ffmpeg',
                '-y',
                '-i', input_path,
                '-ss', str(start_time),
                '-t', str(end_time - start_time),
                '-c', 'copy',  # 재인코딩 없이 복사
                '-avoid_negative_ts', 'make_zero',
                output_path
            ]
            
            process = subprocess.Popen(command, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            out, err = process.communicate()
            
            return process.returncode == 0 and os.path.exists(output_path)
            
        except Exception as e:
            print(f"Segment extraction failed: {str(e)}")
            return False


def prepare_video_pairs(input_root: str, output_root: str) -> List[Tuple[str, str]]:
    """입력 비디오 파일들과 비디오 ID 쌍 준비"""
    
    video_pairs = []
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv']
    
    for root, dirs, files in os.walk(input_root):
        for file_name in files:
            if any(file_name.lower().endswith(ext) for ext in video_extensions):
                input_video_path = os.path.join(root, file_name)
                video_id = os.path.splitext(file_name)[0]
                video_pairs.append((input_video_path, video_id))
    
    return video_pairs


def save_processing_results(results: List[Dict], output_root: str):
    """처리 결과를 JSON으로 저장"""
    
    # 성공적으로 처리된 것들만 필터링
    successful_results = [r for r in results if r and r.get('status') == 'success']
    
    # 전체 세그먼트 정보 구성
    all_segments = {}
    processing_stats = {
        'total_videos': len(results),
        'successful_videos': len(successful_results),
        'total_segments': 0,
        'scene_detection_method': None
    }
    
    for result in successful_results:
        video_id = result['video_id']
        segments = result.get('segments', [])
        
        if segments:
            all_segments[video_id] = segments
            processing_stats['total_segments'] += len(segments)
    
    # 세그먼트 정보 저장
    segments_info_path = os.path.join(output_root, 'segments_info.json')
    with open(segments_info_path, 'w') as f:
        json.dump(all_segments, f, indent=2)
    
    # 처리 통계 저장
    stats_path = os.path.join(output_root, 'processing_stats.json')
    with open(stats_path, 'w') as f:
        json.dump(processing_stats, f, indent=2)
    
    print(f"\n=== Processing Summary ===")
    print(f"Total videos processed: {processing_stats['total_videos']}")
    print(f"Successful videos: {processing_stats['successful_videos']}")
    print(f"Total segments created: {processing_stats['total_segments']}")
    print(f"Segments info saved to: {segments_info_path}")
    print(f"Stats saved to: {stats_path}")


def main():
    parser = argparse.ArgumentParser(description='Enhanced video preprocessing: Compression + Scene Detection + Segmentation')
    
    # 기본 인자들
    parser.add_argument('--input_root', type=str, required=True, help='Input video root directory')
    parser.add_argument('--output_root', type=str, required=True, help='Output root directory')
    
    # 장면 분할 관련 인자들
    parser.add_argument('--segment_videos', action='store_true', 
                       help='Enable scene detection and video segmentation')
    parser.add_argument('--scene_method', type=str, default='auto',
                       choices=['pyscene', 'transnet', 'hybrid', 'auto'],
                       help='Scene detection method')
    parser.add_argument('--scene_threshold', type=float, default=30.0,
                       help='Scene detection threshold for PySceneDetect')
    parser.add_argument('--min_scene_len', type=float, default=1.0,
                       help='Minimum scene length in seconds')
    
    # 압축 관련 인자들  
    parser.add_argument('--target_fps', type=int, default=3,
                       help='Target FPS for compressed videos (baseline uses 3fps)')
    parser.add_argument('--num_workers', type=int, default=None,
                       help='Number of worker processes (default: CPU count)')
    
    args = parser.parse_args()
    
    # 입력 검증
    if not os.path.exists(args.input_root):
        raise ValueError(f"Input root does not exist: {args.input_root}")
    
    if args.input_root == args.output_root:
        raise ValueError("Input and output roots must be different")
    
    # 출력 디렉토리 생성
    os.makedirs(args.output_root, exist_ok=True)
    
    # 장면 분할 기능 체크
    if args.segment_videos and not SCENE_DETECTION_AVAILABLE:
        print("Warning: Scene detection not available. Only compression will be performed.")
        args.segment_videos = False
    
    # 비디오 처리기 초기화
    processor = VideoProcessor(
        output_root=args.output_root,
        segment_videos=args.segment_videos,
        scene_method=args.scene_method,
        scene_threshold=args.scene_threshold,
        min_scene_len=args.min_scene_len,
        target_fps=args.target_fps
    )
    
    # 처리할 비디오 파일들 준비
    video_pairs = prepare_video_pairs(args.input_root, args.output_root)
    
    if not video_pairs:
        print("No video files found in input directory")
        return
    
    print(f"Found {len(video_pairs)} videos to process")
    if args.segment_videos:
        print(f"Scene detection method: {args.scene_method}")
        print(f"Scene threshold: {args.scene_threshold}")
        print(f"Min scene length: {args.min_scene_len}s")
    
    # 멀티프로세싱으로 처리
    num_workers = args.num_workers or cpu_count()
    print(f"Starting processing with {num_workers} workers...")
    
    start_time = time.time()
    
    if num_workers == 1:
        # 단일 프로세스 (디버깅용)
        results = [processor.process_single_video(pair) for pair in video_pairs]
    else:
        # 멀티프로세싱
        with Pool(num_workers) as pool:
            results = pool.map(processor.process_single_video, video_pairs)
    
    end_time = time.time()
    
    # 결과 저장
    save_processing_results(results, args.output_root)
    
    print(f"\nTotal processing time: {end_time - start_time:.2f} seconds")
    print("Processing completed!")


if __name__ == "__main__":
    main()