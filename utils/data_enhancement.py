import os
from turtle import shape
import numpy as np
import random
import cv2
import math
import xml.etree.ElementTree as ET
from utils.cfg import *

def random_padding(img):
    img_h,img_w=img.shape[0],img.shape[1]
    img_w=max(img_h,img_w)
    img_h=min(img_h,img_w)
    up_offset=img_w//2
    down_offset=img_w//2
    left_offset=img_h
    right_offset=img_h
    if len(img.shape)==3:
        img = np.pad(img, pad_width=[(up_offset, down_offset), (left_offset, right_offset),(0,0)], mode='constant', constant_values=random.randint(0,0))
    if len(img.shape)==2:
        img = np.pad(img, pad_width=[(up_offset, down_offset), (left_offset, right_offset)], mode='constant', constant_values=random.randint(0,0))
    return img,left_offset,up_offset

def sp_noise(image,prob):
    '''
    添加椒盐噪声
    prob:噪声比例 
    '''
    output = np.zeros(image.shape,np.uint8)
    thres = 1 - prob 
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            rdn = random.random()
            if rdn < prob:
                output[i][j] = random.randint(0,255)
            else:
                output[i][j] = image[i][j]
    return output

def gasuss_noise(image, mean=0, var=0.005):
    ''' 
        添加高斯噪声
        mean : 均值 
        var : 方差
    '''
    image = np.array(image/255, dtype=float)
    noise = np.random.normal(mean, var, image.shape)
    out = image + noise
    if out.min() < 0:
        low_clip = -1.
    else:
        low_clip = 0.
    out = np.clip(out, low_clip, 1.0)
    out = np.uint8(out*255)
    #cv.imshow("gasuss", out)
    return out

def perspectiveTransform(img,offset,color:int=0):
    img_h=img.shape[0]
    img_w=img.shape[1]
    img_points=[[0,0],[img_w,0],[img_w,img_h],[0,img_h]]
    pers_points=[[random.randint(-offset,offset),random.randint(-offset,offset)],[img_w+random.randint(-offset,offset),random.randint(-offset,offset)],
    [img_w+random.randint(-offset,offset),img_h+random.randint(-offset,offset)],[random.randint(-offset,offset),img_h+random.randint(-offset,offset)]]

    M=cv2.getPerspectiveTransform(np.array(img_points).astype(np.float32),np.array(pers_points).astype(np.float32))

    pers_img=cv2.warpPerspective(img,M,(img_w,img_h),borderValue=(color,color,color))
    return pers_img,M

def rotation(img,angle,color:int=0):
    img_w,img_h=img.shape[1],img.shape[0]
    center=(img_w//2,img_h//2)
    M=cv2.getRotationMatrix2D(center,angle,1.0)
    img_vertexs=np.array([[0,0,1],[img_w,0,1],[img_w,img_h,1],[0,img_h,1]],dtype=np.float32)
    w_vertexs=M.dot(img_vertexs)
    pts=[]
    for i in range(w_vertexs.shape[0]):
        pts.append([(int)(w_vertexs[i][0]/w_vertexs[i][2]),(int)(w_vertexs[i][1]/w_vertexs[i][2])])
    x,y,w,h=cv2.boundingRect(pts)
    r_img=cv2.warpAffine(img,M,(w,h),borderValue=(color,color,color))
    return r_img

def clip(image):
    return np.clip(image, 0, 255).astype(np.uint8)

def change_brightness_and_contrast(img):
    alpha = 0.8 + 0.4*random.random()
    beta = -20 + 40*random.random()
    img = img.astype('float')
    img[:,:,:3] = img[:,:,:3] * (1.0 * alpha) + beta
    return clip(img)

def add_motion_blur(img):
    img = np.array(img)
    degree = random.choice([2,4,6,8])
    angle = 45
    # 这里生成任意角度的运动模糊kernel的矩阵， degree越大，模糊程度越高
    M = cv2.getRotationMatrix2D((degree / 2, degree / 2), angle, 1)
    motion_blur_kernel = np.diag(np.ones(degree))
    motion_blur_kernel = cv2.warpAffine(motion_blur_kernel, M, (degree, degree))
    motion_blur_kernel = motion_blur_kernel / degree
    blurred = cv2.filter2D(img, -1, motion_blur_kernel)

    # convert to uint8
    cv2.normalize(blurred, blurred, 0, 255, cv2.NORM_MINMAX)
    blurred = np.array(blurred, dtype=np.uint8)

    return blurred

###############场景化###############
def naturalize(img):
    random_matrix=np.random.randint(-20,20,size=[img.shape[0],img.shape[1],1])
    return np.clip(img+random_matrix, 0, 255).astype(np.uint8)

###############雾化###############
def atomization(img):
    img_f = img / 255.0
    (row, col, chs) = img.shape

    A = 0.5                               # 亮度
    beta = 0.08                           # 雾的浓度
    size = math.sqrt(max(row, col))      # 雾化尺寸
    center = (row // 2, col // 2)        # 雾化中心
    for j in range(row):
        for l in range(col):
            d = -0.04 * math.sqrt((j-center[0])**2 + (l-center[1])**2) + size
            td = math.exp(-beta * d)
            img_f[j][l][:] = img_f[j][l][:] * td + A * (1 - td)
    
    return (img_f*255).astype(np.uint8)

###############增加划痕###############
def addScratch_h(img):
    for offset in range(2):
        start=random.randint(0,int(0.8*img.shape[0]))
        stop=random.randint(start,int(start+0.2*img.shape[0]))
        for i in range(start,stop):
            begin=random.randint(0,img.shape[1])
            end=random.randint(begin,img.shape[1])
            light=random.random()
            for j in range(begin,end):
                for k in range(img.shape[2]):
                    if light<0.5:
                        img[i][j][k]=random.randint(10,50)
                    else:
                        img[i][j][k]=random.randint(120,150)
    return img

def addScratch_v(img):
    for offset in range(2):
        start=random.randint(0,int(0.9*img.shape[1]))
        stop=random.randint(start,int(start+0.1*img.shape[1]))
        for i in range(start,stop):
            begin=random.randint(0,img.shape[0])
            end=random.randint(begin,img.shape[0])
            light=random.random()
            for j in range(begin,end):
                for k in range(img.shape[2]):
                    if light<0.5:
                        img[j][i][k]=random.randint(10,50)
                    else:
                        img[j][i][k]=random.randint(120,150)
    return img

###############增加阴影###############
def addShadow_h(img):
    for offset in range(2):
        start_v=random.randint(0,img.shape[0])
        stop_v=random.randint(start_v,img.shape[0])
        for i in range(start_v,stop_v):
            for j in range(img.shape[1]):
                    shadow_ratio=1-0.1*random.randint(3,5)
                    for k in range(img.shape[2]):
                        img[i][j][k]=max(0,int(shadow_ratio*img[i][j][k]))               
    return img

def addShadow_v(img):
    for offset in range(2):
        start_h=random.randint(0,img.shape[1])
        stop_h=random.randint(start_h,img.shape[1])
        for i in range(start_h,stop_h):
            for j in range(img.shape[0]):
                    shadow_ratio=1-0.1*random.randint(3,5)
                    for k in range(img.shape[2]):
                        img[j][i][k]=max(0,int(shadow_ratio*img[j][i][k]))               
    return img

###############增加反光###############
def addReflectLight_h(img):
    for offset in range(2):
        start_v=random.randint(0,img.shape[0])
        stop_v=random.randint(start_v,img.shape[0])
        for i in range(start_v,stop_v):
            for j in range(img.shape[1]):
                    shadow_ratio=1+0.1*random.randint(3,5)
                    for k in range(img.shape[2]):
                        img[i][j][k]=min(255,max(0,int(shadow_ratio*img[i][j][k])))
    return img

def addReflectLight_v(img):
    for offset in range(2):
        start_h=random.randint(0,img.shape[1])
        stop_h=random.randint(start_h,img.shape[1])
        for i in range(start_h,stop_h):
            for j in range(img.shape[0]):
                    shadow_ratio=1+0.1*random.randint(3,5)
                    for k in range(img.shape[2]):
                        img[j][i][k]=min(255,max(0,int(shadow_ratio*img[j][i][k])))               
    return img

#毛玻璃效果
def frosted_glass(img):
    dst = np.zeros_like(img)
    #获取图像行和列
    rows, cols = img.shape[:2]
    
    #定义偏移量和随机数
    offsets = 5
    random_num = 0
    
    #毛玻璃效果: 像素点邻域内随机像素点的颜色替代当前像素点的颜色
    for y in range(rows - offsets):
        for x in range(cols - offsets):
            random_num = np.random.randint(0,offsets)
            dst[y,x] = img[y + random_num,x + random_num]
    return dst

def image_fusion(img,fusion_img_path):
    fusion_img_file=os.listdir(fusion_img_path)
    fusion_img=cv2.imread(fusion_img_path+'/'+fusion_img_file[random.randint(0,len(fusion_img_file)-1)],0)
    img_h,img_w=img.shape[:2]
    fusion_img_h,fusion_img_w=fusion_img.shape[:2]
    if fusion_img_h<img_h or fusion_img_w<img_w:
        fusion_img=cv2.resize(fusion_img,(img_w,img_h))
    fusion_img_h,fusion_img_w=fusion_img.shape[:2]
    fusion_img=np.expand_dims(fusion_img,axis=2)
    fusion_img=np.concatenate([fusion_img,fusion_img,fusion_img],axis=-1)
    random_crop_start_x=random.randint(0,fusion_img_w-img_w)
    random_crop_stop_x=random_crop_start_x+img_w
    random_crop_start_y=random.randint(0,fusion_img_h-img_h)
    random_crop_stop_y=random_crop_start_y+img_h
    fusion_img=fusion_img[random_crop_start_y:random_crop_stop_y,random_crop_start_x:random_crop_stop_x]
    # cv2.imshow('1',img)
    # cv2.imshow('f',fusion_img)
    # cv2.imshow('2',(0.7*img.astype(np.float32)+0.3*fusion_img.astype(np.float32)).astype(np.uint8))
    # cv2.waitKey()
    return (0.8*img.astype(np.float32)+0.2*fusion_img.astype(np.float32)).astype(np.uint8)
 
def uniform(start,end):
    return start+(end-start)*random.random()

def mixup(src_img,mixup_img,src_wight:float=uniform(0.7,0.9),mixup_wight:float=uniform(0.1,0.3)):
    if src_img.shape[-1]==mixup_img.shape[-1]:
        x1=random.randint(0,3*mixup_img.shape[1]//4)
        x2=min(mixup_img.shape[1],x1+random.randint(mixup_img.shape[1]//4,3*mixup_img.shape[1]//4))
        y1=random.randint(0,3*mixup_img.shape[0]//4)
        y2=min(mixup_img.shape[0],y1+random.randint(mixup_img.shape[0]//4,3*mixup_img.shape[0]//4))
        mixup_img=cv2.resize(mixup_img[y1:y2,x1:x2].copy(),(src_img.shape[1],src_img.shape[0]))
        return (src_wight*src_img.astype(np.float32)+mixup_wight*mixup_img.astype(np.float32)).astype(np.uint8)
    else:
        return ValueError
        
    

def radial_distortion(img):
    img_h,img_w=img.shape[:2]
    img_x=np.reshape(np.arange(img_h*img_w),newshape=[img_h,img_w])%img_w
    img_y=img_x.T

# def random_brightness(img,brightness_mean,min=0.7,max=1.3):
#     if len(img.shape)==3:
#         hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
#         random_br = np.random.uniform(min,max)
#         mask = hsv[:,:,2] * random_br > 255
#         v_channel = np.where(mask, 255, hsv[:,:,2] * random_br)
#         hsv[:,:,2] = v_channel
 
#         return cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR)
#     elif len(img.shape)==2:
#         random_br = np.random.uniform(min,max)
#         mask = img * random_br > 255
#         img_br = np.where(mask, 255, img * random_br).astype(np.uint8)
        
#         return img_br
#     else:
#         raise ValueError

def random_brightness(img,pre_brightness_mean=0):
    if len(img.shape)==3:
        hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
        if pre_brightness_mean==0:
            brightness_mean=np.mean(hsv[:,:,2])
        else:
            brightness_mean=pre_brightness_mean
        brightness_offset=(1-brightness_mean/255)*brightness_mean*np.random.uniform(0.25,0.5)
        if random.random()<0.5:
            v_channel=(np.clip(hsv[:,:,2]-brightness_offset,0,255)).astype(np.uint8)
        else:
            v_channel=(np.clip(hsv[:,:,2]+brightness_offset,0,255)).astype(np.uint8)
        hsv[:,:,2] = v_channel
 
        return cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR)
    elif len(img.shape)==2:
        if pre_brightness_mean==0:
            brightness_mean=np.mean(img)
        else:
            brightness_mean=pre_brightness_mean
        brightness_offset=(1-brightness_mean/255)*brightness_mean*np.random.uniform(0.25,0.5)
        if random.random()<0.5:

            
            img_br=np.uint8(np.clip(img+brightness_offset,0,255))
        else:
            img_br=np.uint8(np.clip(img-brightness_offset,0,255))
        
        return img_br
    else:
        raise ValueError

def random_contrast(img,pre_brightness_mean=0):
    if len(img.shape)==3:
        hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
        if pre_brightness_mean==0:
            brightness_mean=np.mean(hsv[:,:,2])
        else:
            brightness_mean=pre_brightness_mean
        min_ratio=brightness_mean/255.
        max_ratio=2.-brightness_mean/255.
        random_br = np.random.uniform(min_ratio,max_ratio)
        mask = hsv[:,:,2] * random_br > 255
        v_channel = np.where(mask, 255, hsv[:,:,2] * random_br)
        hsv[:,:,2] = v_channel
 
        return cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR)
    elif len(img.shape)==2:
        if pre_brightness_mean==0:
            brightness_mean=np.mean(img)
        else:
            brightness_mean=pre_brightness_mean
        min_ratio=brightness_mean/255.
        max_ratio=2.-brightness_mean/255.
        random_br = np.random.uniform(min_ratio,max_ratio)
        mask = img * random_br > 255
        img_br = np.where(mask, 255, img * random_br).astype(np.uint8)
        
        return img_br
    else:
        raise ValueError

def translation(img,offset=10,color=0):
    rows,cols=img.shape[0],img.shape[1]
    M=np.float32([[1,0,offset],[0,1,offset]])
    img=cv2.warpAffine(img,M,(cols,rows),borderValue=(color,color,color))
    return img

def flip_img(img,flipCode):
    img = cv2.flip(img, flipCode)
    return img

def Mosaic(imgs:list,label_list:list,model_input_wh:tuple):
    masic_label_list=[]
    img_w=2*model_input_wh[0]
    img_h=2*model_input_wh[1]
    if len(imgs[0].shape)==3:
        masic_img=np.ones(shape=[img_h,img_w,3],dtype=np.uint8)*random.randint(0,255)
    elif len(imgs[0].shape)==2:
        masic_img=np.ones(shape=[img_h,img_w],dtype=np.uint8)*random.randint(0,255)
    else:
        return ValueError
    cx=random.randint(model_input_wh[0]//2,3*model_input_wh[0]//2)
    cy=random.randint(model_input_wh[1]//2,3*model_input_wh[1]//2)

    for img_index in range(len(imgs)):
        h,w=imgs[img_index].shape[0],imgs[img_index].shape[1]
        ###left top
        if img_index == 0:
            x1a, y1a, x2a, y2a = max(0,cx-w),max(0,cy-h),cx,cy
            x1b, y1b, x2b, y2b = max(0, w-(x2a-x1a)), max(0, h-(y2a-y1a)), w, h
            for label in label_list[img_index]:
                bbox=label[0:4]
                masic_bbox_ltx,masic_bbox_lty,masic_bbox_rbx,masic_bbox_rby=max(bbox[0]+cx-w,0),max(bbox[1]+cy-h,0),max(bbox[2]+cx-w,0),max(bbox[3]+cy-h,0)
                if masic_bbox_rbx-masic_bbox_ltx==0 or masic_bbox_rby-masic_bbox_lty==0 or masic_bbox_ltx<0 or masic_bbox_lty<0 or masic_bbox_rbx<0 or masic_bbox_rby<0:
                    continue
                face_landmarks=label[5:5+2*face_landmark_num]
                for i in range(0,len(face_landmarks),2):
                    if face_landmarks[i]>0 and face_landmarks[i+1]>0:
                        face_landmarks[i], face_landmarks[i+1]=face_landmarks[i]+cx-w,face_landmarks[i+1]+cy-h
                        if face_landmarks[i]<0 or face_landmarks[i+1]<0:
                            face_landmarks[i]=-1
                            face_landmarks[i+1]=-1
                
                if (masic_bbox_rbx-masic_bbox_ltx)*(masic_bbox_rby-masic_bbox_lty)/((bbox[2]-bbox[0])*(bbox[3]-bbox[1]))>0.25:
                    label[0:4]=[masic_bbox_ltx,masic_bbox_lty,masic_bbox_rbx,masic_bbox_rby]
                    label[5:5+2*face_landmark_num]=face_landmarks
                    masic_label_list.append(label)

            if len(imgs[img_index].shape)==3:
                masic_img[y1a:y2a,x1a:x2a,:]=imgs[img_index][y1b:y2b,x1b:x2b,:]
            elif len(imgs[img_index].shape)==2:
                masic_img[y1a:y2a,x1a:x2a]=imgs[img_index][y1b:y2b,x1b:x2b]
            else:
                return ValueError
        ###right top
        if img_index == 1:
            x1a, y1a, x2a, y2a = cx, max(0, cy-h), min(cx+w, img_w), cy
            x1b, y1b, x2b, y2b = 0, max(0, h-(y2a-y1a)), min(x2a-x1a, w), h
            for label in label_list[img_index]:
                bbox=label[0:4]
                masic_bbox_ltx,masic_bbox_lty,masic_bbox_rbx,masic_bbox_rby=min(bbox[0]+cx,img_w),max(bbox[1]+cy-h,0),min(bbox[2]+cx,img_w),max(bbox[3]+cy-h,0)
                if masic_bbox_rbx-masic_bbox_ltx==0 or masic_bbox_rby-masic_bbox_lty==0 or masic_bbox_ltx<0 or masic_bbox_lty<0 or masic_bbox_rbx<0 or masic_bbox_rby<0:
                    continue
                face_landmarks=label[5:5+2*face_landmark_num]
                for i in range(0,len(face_landmarks),2):
                    if face_landmarks[i]>0 and face_landmarks[i+1]>0:
                        face_landmarks[i], face_landmarks[i+1]=face_landmarks[i]+cx-w,face_landmarks[i+1]+cy-h
                        if face_landmarks[i]<0 or face_landmarks[i+1]<0:
                            face_landmarks[i]=-1
                            face_landmarks[i+1]=-1
                if (masic_bbox_rbx-masic_bbox_ltx)*(masic_bbox_rby-masic_bbox_lty)/((bbox[2]-bbox[0])*(bbox[3]-bbox[1]))>0.25:
                    label[0:4]=[masic_bbox_ltx,masic_bbox_lty,masic_bbox_rbx,masic_bbox_rby]
                    label[5:5+2*face_landmark_num]=face_landmarks
                    masic_label_list.append(label)

            if len(imgs[img_index].shape)==3:
                masic_img[y1a:y2a,x1a:x2a,:]=imgs[img_index][y1b:y2b,x1b:x2b,:]
            elif len(imgs[img_index].shape)==2:
                masic_img[y1a:y2a,x1a:x2a]=imgs[img_index][y1b:y2b,x1b:x2b]
            else:
                return ValueError
        ###right bottom
        if img_index == 2:
            x1a, y1a, x2a, y2a = cx, cy, min(cx+w, img_w), min(cy+h, img_h)
            x1b, y1b, x2b, y2b = 0, 0, min(w, (x2a-x1a)), min(h, (y2a-y1a))
            for label in label_list[img_index]:
                bbox=label[0:4]
                masic_bbox_ltx,masic_bbox_lty,masic_bbox_rbx,masic_bbox_rby=min(bbox[0]+cx,img_w),min(bbox[1]+cy,img_h),min(bbox[2]+cx,img_w),min(bbox[3]+cy,img_h)
                if masic_bbox_rbx-masic_bbox_ltx==0 or masic_bbox_rby-masic_bbox_lty==0 or masic_bbox_ltx<0 or masic_bbox_lty<0 or masic_bbox_rbx<0 or masic_bbox_rby<0:
                    continue
                face_landmarks=label[5:5+2*face_landmark_num]
                for i in range(0,len(face_landmarks),2):
                    if face_landmarks[i]>0 and face_landmarks[i+1]>0:
                        face_landmarks[i], face_landmarks[i+1]=face_landmarks[i]+cx-w,face_landmarks[i+1]+cy-h
                        if face_landmarks[i]<0 or face_landmarks[i+1]<0:
                            face_landmarks[i]=-1
                            face_landmarks[i+1]=-1
                if (masic_bbox_rbx-masic_bbox_ltx)*(masic_bbox_rby-masic_bbox_lty)/((bbox[2]-bbox[0])*(bbox[3]-bbox[1]))>0.25:
                    label[0:4]=[masic_bbox_ltx,masic_bbox_lty,masic_bbox_rbx,masic_bbox_rby]
                    label[5:5+2*face_landmark_num]=face_landmarks
                    masic_label_list.append(label)

            if len(imgs[img_index].shape)==3:
                masic_img[y1a:y2a,x1a:x2a,:]=imgs[img_index][y1b:y2b,x1b:x2b,:]
            elif len(imgs[img_index].shape)==2:
                masic_img[y1a:y2a,x1a:x2a]=imgs[img_index][y1b:y2b,x1b:x2b]
            else:
                return ValueError
        ###left bottom
        if img_index == 3:
            x1a, y1a, x2a, y2a = max(0, cx - w), cy, cx, min(cy+h, img_h)
            x1b, y1b, x2b, y2b = max(0, w-(x2a-x1a)), 0, w, min(h, y2a-y1a)
            for label in label_list[img_index]:
                bbox=label[0:4]
                masic_bbox_ltx,masic_bbox_lty,masic_bbox_rbx,masic_bbox_rby=max(bbox[0]+cx-w,0),min(bbox[1]+cy,img_h),max(bbox[2]+cx-w,0),min(bbox[3]+cy,img_h)
                if masic_bbox_rbx-masic_bbox_ltx==0 or masic_bbox_rby-masic_bbox_lty==0 or masic_bbox_ltx<0 or masic_bbox_lty<0 or masic_bbox_rbx<0 or masic_bbox_rby<0:
                    continue
                face_landmarks=label[5:5+2*face_landmark_num]
                for i in range(0,len(face_landmarks),2):
                    if face_landmarks[i]>0 and face_landmarks[i+1]>0:
                        face_landmarks[i], face_landmarks[i+1]=face_landmarks[i]+cx-w,face_landmarks[i+1]+cy-h
                        if face_landmarks[i]<0 or face_landmarks[i+1]<0:
                            face_landmarks[i]=-1
                            face_landmarks[i+1]=-1
                if (masic_bbox_rbx-masic_bbox_ltx)*(masic_bbox_rby-masic_bbox_lty)/((bbox[2]-bbox[0])*(bbox[3]-bbox[1]))>0.25:
                    label[0:4]=[masic_bbox_ltx,masic_bbox_lty,masic_bbox_rbx,masic_bbox_rby]
                    label[5:5+2*face_landmark_num]=face_landmarks
                    masic_label_list.append(label)

            if len(imgs[img_index].shape)==3:
                masic_img[y1a:y2a,x1a:x2a,:]=imgs[img_index][y1b:y2b,x1b:x2b,:]
            elif len(imgs[img_index].shape)==2:
                masic_img[y1a:y2a,x1a:x2a]=imgs[img_index][y1b:y2b,x1b:x2b]
            else:
                return ValueError
                
    return masic_img,masic_label_list

def random_cut(img,label_list:list):        
    cut_label_list=[]
    h,w=img.shape[0],img.shape[1]
    cx=w//2
    cy=h//2
    if len(label_list)==0:
        if len(img.shape)==3:
            return img[cy-random.randint(h//4,h//2):cy+random.randint(h//4,h//2),cx-random.randint(w//4,w//2):cx+random.randint(w//4,w//2),:],label_list
        elif len(img.shape)==2:
            return img[cy-random.randint(h//4,h//2):cy+random.randint(h//4,h//2),cx-random.randint(w//4,w//2):cx+random.randint(w//4,w//2)],label_list
        else:
            return ValueError
    else:
        bboxes=[]
        for label in label_list:
            bboxes.append(label[:4])
        # bboxes.append([w,h,0,0])
        boxes_array=np.array(bboxes)
        min_tlx=np.min(boxes_array[:,0])
        min_tly=np.min(boxes_array[:,1])
        min_brx=np.max(boxes_array[:,2])
        min_bry=np.max(boxes_array[:,3])
        
        cut_tlx=int(max(min_tlx-random.randint(w//10,w//5),0))
        cut_tly=int(max(min_tly-random.randint(h//10,h//5),0))
        cut_brx=int(min(min_brx+random.randint(w//10,w//5),w))
        cut_bry=int(min(min_bry+random.randint(h//10,h//5),h))
        
        for label in label_list:
            label[0]-=cut_tlx
            label[1]-=cut_tly
            label[2]-=cut_tlx
            label[3]-=cut_tly
            for i in range(5,5+2*face_landmark_num,2):
                label[i]-=cut_tlx
                label[i+1]-=cut_tly
            cut_label_list.append(label)
        if len(img.shape)==3:
            return img[cut_tly:cut_bry,cut_tlx:cut_brx,:],cut_label_list
        elif len(img.shape)==2:
            return img[cut_tly:cut_bry,cut_tlx:cut_brx],cut_label_list
        else:
            return ValueError

def random_flip(img,boxes):
    if random.random()<0.5:
        img=cv2.transpose(img)
        for i in range(len(boxes)):
            for j in range(0,4,2):
                boxes[i][j],boxes[i][j+1]=boxes[i][j+1],boxes[i][j]
    if random.random()<0.5:
        orientation=random.randint(-1,1)
        img=cv2.flip(img,orientation)
        img_h,img_w=img.shape[0],img.shape[1]
        for i in range(len(boxes)):
            if orientation == -1:
                for j in range(0,4,2):
                    boxes[i][j]=img_w-boxes[i][j]-1
                for j in range(1,4,2):
                    boxes[i][j]=img_h-boxes[i][j]-1
            if orientation == 0:
                for j in range(1,4,2):
                    boxes[i][j]=img_h-boxes[i][j]-1
            if orientation == 1:
                for j in range(0,4,2):
                    boxes[i][j]=img_w-boxes[i][j]-1
            tlx_t,tly_t,brx_t,bry_t,cls_str=boxes[i]
            
            boxes[i]=[min(tlx_t,brx_t),min(tly_t,bry_t),max(tlx_t,brx_t),max(tly_t,bry_t),cls_str]
    
    return img,boxes
    
    
if __name__ == "__main__":
    image_format=['jpg','jpeg', 'bmp', 'png', 'gif','PNG']
    path='/media/adam/dataset/hand/hand_rgb/'
    files=os.listdir(path)
    random.shuffle(files)
    imgs=[]
    label_list=[]
    for file in files:
        if any(file.endswith(ext) for ext in image_format):
            img=cv2.imread(path+file,1)
            if img is None:
                continue
            if not os.path.exists(path+file.split('.')[0]+'.xml'):
                continue
            imgs.append(img)
            tree = ET.parse(path+file.split('.')[0]+'.xml')
            root = tree.getroot()
            size=root.find('size')
            width = float(size.find('width').text)
            height = float(size.find('height').text)
            boxes_labels=[]
            for obj in root.iter('object'):
                cls_name = obj.find('name').text.strip().lower()
                xml_box = obj.find('bndbox')
                xmin = (float(xml_box.find('xmin').text) - 1)
                ymin = (float(xml_box.find('ymin').text) - 1)
                xmax = (float(xml_box.find('xmax').text) - 1)
                ymax = (float(xml_box.find('ymax').text) - 1)
                if  0 <= xmin < width and 0 <= ymin < height and xmin < xmax <= width and ymin < ymax <= height:
                    pass
                else:
                    continue
                tlx,tly,brx,bry=xmin,ymin,xmax,ymax
                boxes_labels.append([tlx,tly,brx,bry,cls_name])
            
            label_list.append(boxes_labels)
            
            new_img,new_boxes=random_cut(img,boxes_labels)
            for box in new_boxes:
                cv2.rectangle(new_img,(int(box[0]),int(box[1])),(int(box[2]),int(box[3])),(0,0,255))
            cv2.imshow('test',new_img)
            cv2.waitKey()
        
        # if len(imgs)==4:
        #     new_img,masic_label_list=Mosaic(imgs,label_list,(416,416))
        #     for box in masic_label_list:
        #         cv2.rectangle(new_img,(int(box[0]),int(box[1])),(int(box[2]),int(box[3])),(0,0,255))
        #     cv2.imshow('test',new_img)
        #     cv2.waitKey()
            
        #     imgs=[]
        #     label_list=[]