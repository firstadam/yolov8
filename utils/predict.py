import sys
import os
from turtle import down, left, right
sys.path.append(os.path.abspath('.'))
import tensorflow as tf
import cv2
import time
import random
import numpy as np
from utils.cfg import img_wh
import copy
from utils.flops import try_count_flops

def random_padding(img,dst_sz):
    img_h,img_w=img.shape[0],img.shape[1]
    x_offset=int(dst_sz[0]*img_h/dst_sz[1]-img_w) if dst_sz[0]*img_h/dst_sz[1]-img_w>=0 else 0 
    y_offset=int(dst_sz[1]*img_w/dst_sz[0]-img_h) if dst_sz[0]*img_h/dst_sz[1]-img_w<0 else 0
    # up_offset=random.randint(0,y_offset)
    # down_offset=y_offset-up_offset
    # left_offset=random.randint(0,x_offset)
    # right_offset=x_offset-left_offset
    up_offset=0
    left_offset=0
    down_offset=y_offset
    right_offset=x_offset
    if len(img.shape)==3:
        img = np.pad(img, pad_width=[(up_offset, down_offset), (left_offset, right_offset),(0,0)], mode='constant', constant_values=0)
    elif len(img.shape)==2:
        img = np.pad(img, pad_width=[(up_offset, down_offset), (left_offset, right_offset)], mode='constant', constant_values=0)
    else:
        raise ValueError
    x_ratio=dst_sz[0]/img.shape[1]
    y_ratio=dst_sz[1]/img.shape[0]
    img_rz=cv2.resize(img,dst_sz)
    return img_rz,up_offset,down_offset,left_offset,right_offset,x_ratio,y_ratio

def predict_with_nms():
    os.environ["CUDA_VISIBLE_DEVICES"]='1'
    recognition_class_dict=['fist','five','Iloveyou','thumbUp','yeah']
    # gpus=tf.config.experimental.list_physical_devices('GPU')
    # print("Num GPUs Available: ", len(gpus))
    # tf.config.experimental.set_visible_devices(gpus[1], 'GPU')
    # recognition_model=tf.keras.models.load_model('/media/adam/资料/text_detectionn_recognition/deeplearning/recognition/models/pb_model_128_128')

    model=tf.saved_model.load('/home/adam/yolo/yolo/models/pb_model')
    # model=tf.keras.models.load_model('/home/adam/yolo/yolo/models/pb_model')
    # flops=try_count_flops(model)
    # print(flops/1000000,"M Flops")
    # return 
    cap=cv2.VideoCapture(0)
    
    while(True):
        ref, img = cap.read()
        if img is None:
            continue
        x_ratio=img.shape[1]/img_wh[0]
        y_ratio=img.shape[0]/img_wh[1]
        img_rz=cv2.resize(img,img_wh)
        img_f=np.array(img_rz).astype(np.float32)
        img_f-=127.5
        img_f/=127.5

        start=time.time()
        if len(img_f.shape)==2:
            predict_out=model(np.expand_dims(np.expand_dims(img_f,axis=0),axis=-1))
        if len(img_f.shape)==3:
            predict_out=model(np.expand_dims(img_f,axis=0))
        end=time.time()
        print(end-start)
        
        predict_out=tf.squeeze(predict_out).numpy().astype(np.float32)
        ##############NMS###############
        obj_threshold=0.6
        score_threshold=0.6
        iou_threshold=0.5
        predict_out=predict_out[np.where(predict_out[:,4]>obj_threshold)]
        predict_loc=predict_out[:,:4]
        predict_obj=predict_out[:,4]
        predict_scores=predict_out[:,4:] if len(predict_out[:,4:].shape)>1 else np.expand_dims(predict_out[:,4:],axis=-1)
        
        predict_cl_idx=np.argmax(predict_scores,axis=-1)
        predict_cl_score=np.max(predict_scores,axis=-1)
        
        predict_cl_score_idx=np.where(predict_cl_score>score_threshold)
        
        predict_loc=predict_loc[predict_cl_score_idx]
        predict_cl_score=predict_cl_score[predict_cl_score_idx]
        predict_cl_idx=predict_cl_idx[predict_cl_score_idx]
        
        index=np.argsort(predict_cl_score[::-1])

        tlx=predict_loc[:,0]-predict_loc[:,2]/2
        tly=predict_loc[:,1]-predict_loc[:,3]/2
        brx=predict_loc[:,0]+predict_loc[:,2]/2
        bry=predict_loc[:,1]+predict_loc[:,3]/2
        areas=predict_loc[:,2]*predict_loc[:,3]
        keep=[]
        while index.size>0:
            i=index[0]
            keep.append(i)
            
            intersection_tlx=np.maximum(tlx[i],tlx[index[1:]])
            intersection_tly=np.maximum(tly[i],tly[index[1:]])
            intersection_brx=np.minimum(brx[i],brx[index[1:]])
            intersection_bry=np.minimum(bry[i],bry[index[1:]])
            
            intersection_w=np.maximum(0,intersection_brx-intersection_tlx)
            intersection_h=np.maximum(0,intersection_bry-intersection_tly)
            
            intersection_areas = intersection_w*intersection_h
            
            ious = intersection_areas / (areas[i]+areas[index[1:]] - intersection_areas)
            
            iou_idx = np.where(ious<=iou_threshold)[0]

            index=index[iou_idx+1]
        ################output#################
        recognition_imgs=[]
        bboxes=[]
        for idx in keep:
            x1=int(tlx[idx]*x_ratio)
            y1=int(tly[idx]*y_ratio)
            x2=int(brx[idx]*x_ratio)
            y2=int(bry[idx]*y_ratio)
            
            bboxes.append([x1,y1,x2,y2])
            
        #     crop_x1=max(0,x1-10)
        #     crop_y1=max(0,y1-10)
        #     crop_x2=min(img.shape[1],x2+10)
        #     crop_y2=min(img.shape[0],y2+10)
            
        #     crop_img=img[crop_y1:crop_y2,crop_x1:crop_x2,:].copy()
        #     crop_img,_up_offset,_down_offset,_left_offset,_right_offset,_x_ratio,_y_ratio=random_padding(crop_img,(128,128))
        #     crop_img=np.array(crop_img).astype(np.float32)
        #     crop_img-=127.5
        #     crop_img/=127.5
        #     # crop_img=np.expand_dims(crop_img,axis=0)
        #     recognition_imgs.append(crop_img)
        if len(bboxes)>0:
            # recognition_result=tf.squeeze(recognition_model(np.array(recognition_imgs))).numpy()
            
            # recognition_max_result=np.argmax(recognition_result,axis=-1)
            for i in range(len(bboxes)):
                # if len(recognition_result.shape)>1:
                #     if recognition_result[i,recognition_max_result[i]]>0.9:
                #         recognition_cls=recognition_class_dict[recognition_max_result[i]]
                #     else:
                #         recognition_cls=''

                # else:
                #     if recognition_result[recognition_max_result]>0.9:
                #         recognition_cls=recognition_class_dict[recognition_max_result]
                #     else:
                #         recognition_cls=''
                cv2.rectangle(img,(bboxes[i][0],bboxes[i][1]),(bboxes[i][2],bboxes[i][3]),(255,0,255),1)
                cv2.putText(img,'hand',(bboxes[i][0],bboxes[i][1]),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),1)

        cv2.imshow('test',img)
        cv2.waitKey(5)
    # print('precision:',cnt/len(files))

def predict():
    class_dict='-.0123456789'
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    model=tf.saved_model.load(r'D:\workspace\text_detection_recognition\detection\yolo\model_files\pb_model')
    path=r'D:\workspace\text_detection_recognition\detection\SSD\test_imgs'
    cnt=0
    files=os.listdir(path)
    for file_name in files:
        print(file_name)
        img=cv2.imread(path+'/'+file_name,0)
        if img is None:
            continue
        img_padding=random_padding(img,(300,300))
        img_f=np.array(img_padding[0]).astype(np.float32)
        img_f-=127.5
        img_f/=127.5

        predict_out=model(np.expand_dims(np.expand_dims(img_f,axis=0),axis=-1))
        
        predict_out=tf.squeeze(predict_out).numpy().astype(np.float32)

        for i in range(predict_out.shape[0]):
            x1=int(predict_out[i][2]*300.)
            y1=int(predict_out[i][3]*300.)
            x2=int(predict_out[i][4]*300.)
            y2=int(predict_out[i][5]*300.)

            class_idx=predict_out[i][0]-1
            class_name=class_dict[int(class_idx)]
            cv2.rectangle(img_padding[0],(x1,y1),(x2,y2),(0,0,255),1)
            cv2.putText(img_padding[0],class_name,(x1,y1),cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),1)
        cv2.imshow('test',img_padding[0])
        cv2.waitKey(0)


if __name__ == "__main__":
    predict_with_nms()    