import os
import sys
GPU='0'
class_dict=['face','phone','smoke']
face_landmark_num=20
head_angle=270
head_angle_bin=3
topk=30

imgs_path='/media/adam/dataset/hand/hand_rgb'
labels_path='/media/adam/dataset/hand/hand_rgb'
mixup_imgs_path='/home/adam/yolo/yolo/mixup'

img_wh=(416,416)
batch_size=24

anchors=[[[13,10],[30,16],[33,23]],[[61,30],[62,50],[119,40]],[[116,100],[198,65],[300,120]]]

save_interval=1000

FineTune=False

checkpoints_path='models/chechpoints/yolov5s'
pb_model_path='models/pb_model'
if not os.path.exists(checkpoints_path):
    os.makedirs(checkpoints_path)
if not os.path.exists(pb_model_path):
    os.makedirs(pb_model_path)