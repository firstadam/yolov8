import sys
import os
sys.path.append(os.path.abspath('.'))
import tensorflow as tf
import numpy as np
import cv2
import random
from utils.cfg import *
import time

def infer_with_nms():
    img_size=(416,416)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    interpreter = tf.lite.Interpreter(model_path="models/tflite_model/yolov5.tflite")
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    input_shape = input_details[0]['shape']
    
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
            input_data = np.expand_dims(np.expand_dims(img_f,axis=0),axis=-1)
        if len(img_f.shape)==3:
            input_data = np.expand_dims(img_f,axis=0)
    
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        output_data = interpreter.get_tensor(output_details[0]['index'])
        end=time.time()
        print(end-start)

        predict_out=tf.squeeze(output_data).numpy().astype(np.float32)
        ##########decode#################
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
            
            # crop_x1=max(0,x1-10)
            # crop_y1=max(0,y1-10)
            # crop_x2=min(img.shape[1],x2+10)
            # crop_y2=min(img.shape[0],y2+10)
            
            # crop_img=img[crop_y1:crop_y2,crop_x1:crop_x2,:].copy()
            # crop_img,_up_offset,_down_offset,_left_offset,_right_offset,_x_ratio,_y_ratio=random_padding(crop_img,(128,128))
            # crop_img=np.array(crop_img).astype(np.float32)
            # crop_img-=127.5
            # crop_img/=127.5
            # # crop_img=np.expand_dims(crop_img,axis=0)
            # recognition_imgs.append(crop_img)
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
                # print('111111111111111111111111:',len(bboxes))
                cv2.rectangle(img,(bboxes[i][0],bboxes[i][1]),(bboxes[i][2],bboxes[i][3]),(255,0,255),1)
                cv2.putText(img,'hand',(bboxes[i][0],bboxes[i][1]),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),1)

        cv2.imshow('test',img)
        cv2.waitKey(5)
    
def infer():
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    interpreter = tf.lite.Interpreter(model_path="model_files/tflite_model/pelee_ssd.tflite")
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    input_shape = input_details[0]['shape']
    img=cv2.imread('test_imgs/220.jpg',0)
    img_padding=random_padding(img,(300,300))

    img_f=np.array(img_padding[0]).astype(np.float32)
    img_f-=127.5
    img_f/=127.5

    # print(input_shape)
    # print(img_f.shape)
    input_data = np.expand_dims(np.expand_dims(img_f,axis=0),axis=-1)
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    output_data = interpreter.get_tensor(output_details[0]['index'])

    predict_out=tf.squeeze(output_data).numpy().astype(np.float32)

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

if __name__=='__main__':
    infer_with_nms()