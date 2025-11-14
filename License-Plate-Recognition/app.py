from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
import os
import cv2
import torch
import time
from werkzeug.utils import secure_filename
from PIL import Image
import function.utils_rotate as utils_rotate
import function.helper as helper

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['RESULT_FOLDER'] = 'static/results'


app.config['CROP_FOLDER'] = 'static/crops'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Tạo thư mục nếu chưa tồn tại
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULT_FOLDER'], exist_ok=True)
os.makedirs(app.config['CROP_FOLDER'], exist_ok=True)

# Các định dạng file được phép
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}
ALLOWED_VIDEO_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'flv', 'wmv'}

# Load YOLOv5 models
print("Loading YOLOv5 models...")
try:
    yolo_LP_detect = torch.hub.load('yolov5', 'custom', path='model/LP_detector.pt', force_reload=True, source='local')
    yolo_license_plate = torch.hub.load('yolov5', 'custom', path='model/LP_ocr.pt', force_reload=True, source='local')
    yolo_license_plate.conf = 0.60
    print("Models loaded successfully!")
except Exception as e:
    print(f"Error loading models: {e}")
    yolo_LP_detect = None
    yolo_license_plate = None

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def allowed_video_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_VIDEO_EXTENSIONS

def process_license_plate(image_path):
    """
    Xử lý nhận dạng biển số từ ảnh
    """
    try:
        img = cv2.imread(image_path)
        if img is None:
            return None, "Không thể đọc file ảnh", None, None
        
        # Tạo timestamp để tránh trùng tên file
        timestamp = int(time.time())
        
        # Detect license plates
        plates = yolo_LP_detect(img, size=640)
        list_plates = plates.pandas().xyxy[0].values.tolist()
        list_read_plates = set()
        crop_files = []  # Danh sách file crop được tạo
        
        if len(list_plates) == 0:
            # Nếu không detect được plate, thử đọc toàn bộ ảnh
            lp = helper.read_plate(yolo_license_plate, img)
            if lp != "unknown":
                cv2.putText(img, lp, (7, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36,255,12), 2)
                list_read_plates.add(lp)
        else:
            # Xử lý từng plate được detect
            for plate_idx, plate in enumerate(list_plates):
                x = int(plate[0])  # xmin
                y = int(plate[1])  # ymin
                w = int(plate[2] - plate[0])  # xmax - xmin
                h = int(plate[3] - plate[1])  # ymax - ymin  
                crop_img = img[y:y+h, x:x+w]
                cv2.rectangle(img, (int(plate[0]),int(plate[1])), (int(plate[2]),int(plate[3])), color = (0,0,225), thickness = 2)
                
                # Lưu ảnh crop
                crop_filename = f"crop_{timestamp}_{plate_idx}.jpg"
                crop_path = os.path.join(app.config['CROP_FOLDER'], crop_filename)
                cv2.imwrite(crop_path, crop_img)
                crop_files.append(crop_filename)
                
                # Thử nhiều góc xoay khác nhau
                lp = ""
                best_crop = crop_img  # Lưu crop tốt nhất
                for cc in range(0,2):
                    for ct in range(0,2):
                        rotated_crop = utils_rotate.deskew(crop_img, cc, ct)
                        lp = helper.read_plate(yolo_license_plate, rotated_crop)
                        if lp != "unknown":
                            list_read_plates.add(lp)
                            cv2.putText(img, lp, (int(plate[0]), int(plate[1]-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36,255,12), 2)
                            # Lưu crop đã xoay tốt nhất
                            # best_crop_filename = f"crop_best_{timestamp}_{plate_idx}_{lp}.jpg"
                            # best_crop_path = os.path.join(app.config['CROP_FOLDER'], best_crop_filename)
                            # cv2.imwrite(best_crop_path, rotated_crop)
                            # crop_files.append(best_crop_filename)
                            break
                    if lp != "unknown":
                        break
        
        # Lưu ảnh kết quả
        result_filename = f"result_{timestamp}.jpg"
        result_path = os.path.join(app.config['RESULT_FOLDER'], result_filename)
        cv2.imwrite(result_path, img)
        
        return list(list_read_plates), None, result_filename, crop_files
        
    except Exception as e:
        return None, f"Lỗi xử lý ảnh: {str(e)}", None, None

def process_video_license_plate(video_path):
    """
    Xử lý nhận dạng biển số từ video
    """
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None, "Không thể đọc file video", None, None, None
        
        # Lấy thông tin video
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Tạo timestamp để tránh trùng tên file
        timestamp = int(time.time())
        
        # Chuẩn bị video output
        output_filename = f"result_video_{timestamp}.mp4"
        output_path = os.path.join(app.config['RESULT_FOLDER'], output_filename)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        detected_plates = set()
        frame_count = 0
        plates_by_frame = {}
        video_crop_files = []  # Danh sách file crop từ video
        
        print(f"Processing video: {total_frames} frames at {fps} FPS")
        
        # Xử lý từng frame (có thể skip frame để tăng tốc)
        skip_frames = 5  # Xử lý mỗi 5 frame để tăng tốc
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Skip frames để tăng tốc xử lý
            if frame_count % skip_frames != 0:
                out.write(frame)
                continue
            
            # Detect license plates trong frame
            plates = yolo_LP_detect(frame, size=640)
            list_plates = plates.pandas().xyxy[0].values.tolist()
            frame_plates = []
            
            if len(list_plates) == 0:
                # Thử nhận dạng toàn bộ frame
                lp = helper.read_plate(yolo_license_plate, frame)
                if lp != "unknown":
                    cv2.putText(frame, lp, (7, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36,255,12), 2)
                    detected_plates.add(lp)
                    frame_plates.append(lp)
            else:
                # Xử lý từng plate được detect
                for plate_idx, plate in enumerate(list_plates):
                    x = int(plate[0])  # xmin
                    y = int(plate[1])  # ymin
                    w = int(plate[2] - plate[0])  # xmax - xmin
                    h = int(plate[3] - plate[1])  # ymax - ymin  
                    crop_img = frame[y:y+h, x:x+w]
                    cv2.rectangle(frame, (int(plate[0]),int(plate[1])), (int(plate[2]),int(plate[3])), color = (0,0,225), thickness = 2)
                    
                    # Lưu crop từ video (chỉ lưu từ frame có biển số)
                    if frame_count % 30 == 0:  # Lưu mỗi 30 frame để tránh quá nhiều file
                        crop_filename = f"video_crop_{timestamp}_frame{frame_count}_plate{plate_idx}.jpg"
                        crop_path = os.path.join(app.config['CROP_FOLDER'], crop_filename)
                        cv2.imwrite(crop_path, crop_img)
                        video_crop_files.append(crop_filename)
                    
                    # Thử nhiều góc xoay
                    lp = ""
                    for cc in range(0,2):
                        for ct in range(0,2):
                            rotated_crop = utils_rotate.deskew(crop_img, cc, ct)
                            lp = helper.read_plate(yolo_license_plate, rotated_crop)
                            if lp != "unknown":
                                detected_plates.add(lp)
                                frame_plates.append(lp)
                                cv2.putText(frame, lp, (int(plate[0]), int(plate[1]-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36,255,12), 2)
                                
                                # Lưu crop tốt nhất từ video
                                # if frame_count % 30 == 0:
                                #     best_crop_filename = f"video_crop_best_{timestamp}_frame{frame_count}_{lp}.jpg"
                                #     best_crop_path = os.path.join(app.config['CROP_FOLDER'], best_crop_filename)
                                #     cv2.imwrite(best_crop_path, rotated_crop)
                                #     video_crop_files.append(best_crop_filename)
                                # break
                        if lp != "unknown":
                            break
            
            # Lưu thông tin frame
            if frame_plates:
                plates_by_frame[frame_count] = frame_plates
            
            # Thêm thông tin frame number
            cv2.putText(frame, f"Frame: {frame_count}/{total_frames}", (10, height-30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            
            # Ghi frame vào video output
            out.write(frame)
            
            # Progress logging
            if frame_count % 100 == 0:
                print(f"Processed {frame_count}/{total_frames} frames")
        
        cap.release()
        out.release()
        
        # Tạo statistics
        stats = {
            'total_frames': total_frames,
            'processed_frames': frame_count,
            'fps': fps,
            'duration': total_frames / fps if fps > 0 else 0,
            'unique_plates': len(detected_plates),
            'plates_by_frame': plates_by_frame,
            'crop_files': video_crop_files
        }
        
        return list(detected_plates), None, output_filename, stats
        
    except Exception as e:
        return None, f"Lỗi xử lý video: {str(e)}", None, None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        flash('Không có file nào được chọn')
        return redirect(request.url)
    
    file = request.files['file']
    if file.filename == '':
        flash('Không có file nào được chọn')
        return redirect(request.url)
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        # Thêm timestamp để tránh trùng tên file
        filename = f"{int(time.time())}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Xử lý nhận dạng biển số
        if yolo_LP_detect is None or yolo_license_plate is None:
            flash('Models chưa được load thành công')
            return redirect(url_for('index'))
        
        plates, error, result_image, crop_files = process_license_plate(filepath)
        
        if error:
            flash(error)
            return redirect(url_for('index'))
        
        return render_template('result.html', 
                             plates=plates, 
                             result_image=result_image,
                             original_image=filename,
                             crop_files=crop_files)
    
    flash('Định dạng file không được hỗ trợ. Vui lòng chọn file: png, jpg, jpeg, gif, bmp')
    return redirect(url_for('index'))

@app.route('/upload_video', methods=['POST'])
def upload_video():
    if 'file' not in request.files:
        flash('Không có file nào được chọn')
        return redirect(request.url)
    
    file = request.files['file']
    if file.filename == '':
        flash('Không có file nào được chọn')
        return redirect(request.url)
    
    if file and allowed_video_file(file.filename):
        filename = secure_filename(file.filename)
        # Thêm timestamp để tránh trùng tên file
        filename = f"{int(time.time())}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Xử lý nhận dạng biển số trong video
        if yolo_LP_detect is None or yolo_license_plate is None:
            flash('Models chưa được load thành công')
            return redirect(url_for('index'))
        
        plates, error, result_video, stats = process_video_license_plate(filepath)
        
        if error:
            flash(error)
            return redirect(url_for('index'))
        
        return render_template('video_result.html', 
                             plates=plates, 
                             result_video=result_video,
                             original_video=filename,
                             stats=stats)
    
    flash('Định dạng file không được hỗ trợ. Vui lòng chọn file: mp4, avi, mov, mkv, flv, wmv')
    return redirect(url_for('index'))

@app.route('/api/upload', methods=['POST'])
def api_upload():
    """API endpoint để upload và xử lý ảnh"""
    if 'file' not in request.files:
        return jsonify({'error': 'Không có file nào được gửi'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Không có file nào được chọn'}), 400
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filename = f"{int(time.time())}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        if yolo_LP_detect is None or yolo_license_plate is None:
            return jsonify({'error': 'Models chưa được load thành công'}), 500
        
        plates, error, result_image = process_license_plate(filepath)
        
        if error:
            return jsonify({'error': error}), 500
        
        return jsonify({
            'success': True,
            'plates': plates,
            'result_image': url_for('static', filename=f'results/{result_image}'),
            'count': len(plates)
        })
    
    return jsonify({'error': 'Định dạng file không được hỗ trợ'}), 400

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)