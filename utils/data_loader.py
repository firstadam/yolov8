import sys
import os
sys.path.append(os.path.abspath('.'))
import numpy as np
import os
import cv2
from utils.data_enhancement import *
from utils.cfg import *
import random
import time
import tensorflow as tf
import json
import math

class data_loader():
    def __init__(self,imgs_path,labels_path,mixup_imgs_path,img_wh,anchors,batch_size,label_file_type,ENHENCEMENTABLE=True,DISPLAY=False):
        self.ANGLE_N=(head_angle+0.001)/2.
        self.obj_idx=0
        self.imgs_path=imgs_path
        self.labels_path=labels_path
        self.mixup_imgs_path=mixup_imgs_path
        self.img_wh=img_wh
        self.anchors=anchors
        self.batch_size=batch_size
        self.label_file_type=label_file_type
        self.ENHENCEMENTABLE=ENHENCEMENTABLE
        self.DISPLAY=DISPLAY
        self.file_list=self.file_load(imgs_path=self.imgs_path,labels_path=self.labels_path,label_file_type=self.label_file_type)
        self.mixup_img_files=self.traversal_files(self.mixup_imgs_path)
        
    def get_anchor_info(self,img_wh,anchors):
        anchor_info_n=0
        step=[8,16,32]
        feature_size=[[img_wh[0]//8,img_wh[1]//8],\
                [img_wh[0]//16,img_wh[1]//16],\
                [img_wh[0]//32,img_wh[1]//32]]
        for i in range(len(feature_size)):
            anchor_info_n+=feature_size[i][0]*feature_size[i][1]*len(anchors[i])
            
        anchors_info=np.zeros(shape=[1,len(anchors[0])*5],dtype=np.float32)
        for i in range(len(feature_size)):
            anchors_info_t=np.zeros(shape=[feature_size[i][0]*feature_size[i][1],1],dtype=np.float32)
            
            grides_x_t=(np.reshape(np.arange(feature_size[i][0]*feature_size[i][1],dtype=np.float32),newshape=[feature_size[i][1],feature_size[i][0]])%feature_size[i][0])
            grides_y_t=(np.reshape(np.arange(feature_size[i][0]*feature_size[i][1],dtype=np.float32),newshape=[feature_size[i][1],feature_size[i][0]])//feature_size[i][0])
            grides_step=np.ones(shape=[feature_size[i][1]*feature_size[i][0],1],dtype=np.float32)*step[i]
            grides_x=np.reshape(grides_x_t,newshape=[feature_size[i][0]*feature_size[i][1],1])
            grides_y=np.reshape(grides_y_t,newshape=[feature_size[i][0]*feature_size[i][1],1])
            
            for j in range(len(anchors[i])):
                anchor_w=anchors[i][j][0]
                anchor_h=anchors[i][j][1]
                anchors_w=np.ones(shape=(feature_size[i][0]*feature_size[i][1],1),dtype=np.float32)*anchor_w
                anchors_h=np.ones(shape=(feature_size[i][0]*feature_size[i][1],1),dtype=np.float32)*anchor_h
                
                anchors_info_t=np.concatenate([anchors_info_t,grides_x,grides_y,anchors_w,anchors_h,grides_step],axis=1)

            anchors_info=np.concatenate([anchors_info,anchors_info_t[:,1:]],axis=0)
            
        return np.reshape(anchors_info[1:,:],newshape=[anchor_info_n,5])

    def file_load(self,imgs_path,labels_path,label_file_type:str):
        image_format=['jpg','jpeg','png','PNG']
        # 递归遍历目录
        files=[]
        g = os.walk(labels_path)  
        for labels_path,dir_list,file_list in g:  
            for file_name in file_list:
                if any(file_name.endswith(ext) for ext in image_format):
                    img_path=imgs_path+'/'+file_name
                    label_path=labels_path+'/'+file_name.split('.')[0]+'.'+label_file_type
                    if os.path.exists(label_path):
                        files.append([img_path,label_path])
        return files

    def traversal_files(self,path,file_ext:list=['jpg','jpeg','png','PNG']):
        files=[]
        g = os.walk(path)  
        for path,dir_list,file_list in g:  
            for file_name in file_list:  
                if any(file_name.endswith(ext) for ext in file_ext):
                    files.append(os.path.join(path, file_name))
        return files
        
    def label_analyse(self,label_path):
            if label_path.endswith('.json'):
                with open(label_path,mode='r',encoding='utf-8') as js:
                    labels=[]
                    js_data=json.load(js)
                    shapes=js_data['shapes']
                    for shape in shapes:
                        label=[-1]*(5+2*face_landmark_num+6+1)  #bbox+obj_cls+face_kpts+head_posture_cls+head_posture_val
                        if shape['shape_type']=='rectangle':
                            points_t=shape['points']
                            ltx,lty,rbx,rby=points_t[0][0],points_t[0][1],points_t[1][0],points_t[1][1]
                            obj_cls_idx=class_dict.index(shape['label'])
                            label[0],label[1],label[2],label[3]=ltx,lty,rbx,rby
                            label[4]=obj_cls_idx
                            label[-1]=shape['group_id']
                        if shape['shape_type']=='point':
                            points_t=shape['points']
                            if shape['label']=='roll':
                                roll_cls=math.ceil((points_t[0][1]+head_angle/2.0)/3.0)
                                roll_val=points_t[0][1]/self.ANGLE_N
                                label[4+2*face_landmark_num+1]=roll_cls
                                label[4+2*face_landmark_num+4]=roll_val
                                label[-1]=shape['group_id']
                            elif shape['label']=='pitch':
                                pitch_cls=math.ceil((points_t[0][1]+head_angle/2.0)/3.0)
                                pitch_val=points_t[0][1]/self.ANGLE_N
                                label[4+2*face_landmark_num+2]=pitch_cls
                                label[4+2*face_landmark_num+3]=pitch_val
                                label[-1]=shape['group_id']
                            elif shape['label']=='yaw':
                                yaw_cls=math.ceil((points_t[0][1]+head_angle/2.0)/3.0)
                                yaw_val=points_t[0][1]/self.ANGLE_N
                                label[4+2*face_landmark_num+3]=yaw_cls
                                label[4+2*face_landmark_num+6]=yaw_val
                                label[-1]=shape['group_id']
                            else:    
                                x,y=points_t[0][0],points_t[0][1],points_t[0][0]
                                pt_label=int(shape['label'])
                                label[2*(pt_label-1)+5],label[2*(pt_label-1)+6]=x,y
                                label[-1]=shape['group_id']
                        if len(labels)==0:
                            labels.append(label)
                            continue
                        cnt=0
                        for i in range(len(labels)):
                            if labels[i][4]==0 and labels[i][-1]==label[-1]:#标签是人脸，且group_id相同
                                cnt+=1
                                for j in range(len(label)):
                                    if labels[i][j]==-1:
                                        labels[i][j]=label[j]
                                break
                        if cnt==0:
                            labels.append(label)
                return labels

    def generate_gt(self,gt_labels,img_wh):
        def get_feature_map(step:int):
            feature_map_col=np.reshape(np.arange(0,(img_wh[0]//step)*(img_wh[1]//step),dtype=tf.float32),newshape=[img_wh[1]//step,img_wh[0]//step])%(img_wh[1]//step)
            feature_map_row=tf.reshape(np.arange(0,(img_wh[0]//step)*(img_wh[1]//step),dtype=tf.float32),newshape=[img_wh[1]//step,img_wh[0]//step])/(img_wh[0]//step)

            feature_map=np.concatenate([np.expand_dims(feature_map_col,axis=-1),np.expand_dims(feature_map_row,axis=-1)],axis=-1)
            feature_map=np.reshape(feature_map,newshape=[feature_map.shape[0]*feature_map.shape[0],feature_map.shape[-1]])

            return feature_map
        ###堆叠不同步长的特征图
        feature_map=np.concatenate([get_feature_map(step=8)*8.,get_feature_map(step=16)*16.,get_feature_map(step=32)*32.],axis=0)
        ground_truth=-np.ones(shape=[feature_map.shape[0],12+2*face_landmark_num])
        ###对label的bounding box从小到大排序,避免大的bounding box挤走小bounding box的候选正样本数量
        gt_labels.sort(key=lambda x:(x[3]-x[1])*(x[4]-x[2]))
        ###判断feature map中的位置是否在ground truth的bounding box中
        for label in gt_labels:
            feature_map_lt_diff=feature_map-np.expand_dims(np.array([label[1],label[2]]),axis=0)
            feature_map_rb_diff=feature_map-np.expand_dims(np.array([label[3],label[4]]),axis=0)

            feature_map_lt_diff_flag=np.where(feature_map_lt_diff>0,1.,0.)
            feature_map_rb_diff_flag=np.where(feature_map_rb_diff<0,1.,0.)

            feature_map_diff_flag=np.concatenate([feature_map_lt_diff_flag,feature_map_rb_diff_flag],axis=-1)
            feature_map_diff_flag_sum=np.sum(feature_map_diff_flag,axis=-1)

            ###生成候选标签
            ground_truth[...,0]=np.where(feature_map_diff_flag_sum+ground_truth[...,0]==3.,label[0],ground_truth[...,0]) ###目标标号
            ground_truth[...,5]=np.where(feature_map_diff_flag_sum+ground_truth[...,0]==3.,label[5],ground_truth[...,5]) ###目标类别
            ground_truth[...,6+2*face_landmark_num]=np.where(feature_map_diff_flag_sum+ground_truth[...,0]==3.,\
                                                             label[6+2*face_landmark_num],ground_truth[...,6+2*face_landmark_num]) ###目标roll类别
            ground_truth[...,6+2*face_landmark_num+1]=np.where(feature_map_diff_flag_sum+ground_truth[...,0]==3.,\
                                                             label[6+2*face_landmark_num+1],ground_truth[...,6+2*face_landmark_num+1]) ###目标pitch类别
            ground_truth[...,6+2*face_landmark_num+2]=np.where(feature_map_diff_flag_sum+ground_truth[...,0]==3.,\
                                                             label[6+2*face_landmark_num+2],ground_truth[...,6+2*face_landmark_num+2]) ###目标yaw类别
            ground_truth[...,6+2*face_landmark_num+3]=np.where(feature_map_diff_flag_sum+ground_truth[...,0]==3.,\
                                                             label[6+2*face_landmark_num+3],ground_truth[...,6+2*face_landmark_num+3]) ###目标roll类别
            ground_truth[...,6+2*face_landmark_num+4]=np.where(feature_map_diff_flag_sum+ground_truth[...,0]==3.,\
                                                             label[6+2*face_landmark_num+4],ground_truth[...,6+2*face_landmark_num+4]) ###目标pitch类别
            ground_truth[...,6+2*face_landmark_num+5]=np.where(feature_map_diff_flag_sum+ground_truth[...,0]==3.,\
                                                             label[6+2*face_landmark_num+5],ground_truth[...,6+2*face_landmark_num+5]) ###目标yaw类别
            ###bbox
            for i in range(1,5,2):
                ground_truth[...,i]=np.where(feature_map_diff_flag_sum+ground_truth[...,0]==3.,label[i],ground_truth[...,i])/img_wh[0]
                ground_truth[...,i+1]=np.where(feature_map_diff_flag_sum+ground_truth[...,0]==3.,label[i+1],ground_truth[...,i+1])/img_wh[1]
            ###face landmark
            for j in range(6,6+2*face_landmark_num,2):
                ground_truth[...,j]=np.where(feature_map_diff_flag_sum+ground_truth[...,0]==3.,label[j],ground_truth[...,j])/img_wh[0]
                ground_truth[...,j+1]=np.where(feature_map_diff_flag_sum+ground_truth[...,0]==3.,label[j+1],ground_truth[...,j+1])/img_wh[1]

        return ground_truth

    def single_generate(self,img_path,label_path):
        img=cv2.imread(img_path)
        if img is None:
            return None,None
        labels=self.label_analyse(label_path)
        
        if self.ENHENCEMENTABLE:
            if random.random()<0.2:
                img_list=[]
                label_list=[]
                random_samples=random.sample(self.file_list,3)
                for random_sample in random_samples:
                    img_masic=cv2.imread(random_sample[0])
                    if img_masic is None:
                        break
                    img_list.append(img_masic)
                    label_list.append(self.label_analyse(random_sample[1]))
                img_list.append(img)
                label_list.append(labels)
                if len(img_list)==4:
                    img,labels=Mosaic(img_list,label_list,self.img_wh)
            if random.random()<0.3:
                img,labels=random_cut(img,labels)
            # if random.random()<0.2:
            #     img,labels=random_flip(img,labels)
            if random.random()<0.15:
                img=gasuss_noise(img)
            if random.random()<0.15:
                img=sp_noise(img,prob=0.001)
            if random.random()<0.15:
                ksize=[3,5,7]
                ks_index=random.randint(0,2)
                img=cv2.GaussianBlur(img,ksize=(ksize[ks_index],ksize[ks_index]),sigmaX=0,sigmaY=0)
            if random.random()<0.08:
                random_mixup_img=cv2.imread(random.sample(self.mixup_img_files,1)[0])
                if random_mixup_img is not None:
                    img=mixup(img,random_mixup_img)
        #----------------------------img normalize----------------------------#
        w_ratio=self.img_wh[0]/img.shape[1]
        h_ratio=self.img_wh[1]/img.shape[0]
        img=cv2.resize(img,self.img_wh)
        img_f=img.astype(np.float32)
        img_f-=127.5
        img_f/=127.5
        for i in range(len(labels)):
            for j in range(0,4,2):
                labels[i][j]*=w_ratio
                labels[i][j+1]*=h_ratio
            for k in range(5,5+2*face_landmark_num,2):
                labels[i][k]*=w_ratio
                labels[i][k+1]*=h_ratio
            self.obj_idx+=1
            labels[i].insert(0,self.obj_idx)
        #-----------------------------------------------------------------------#
        ground_truth=self.generate_gt(gt_labels=labels,img_wh=self.img_wh)
        
        return img_f,ground_truth
    
    def batch_generate(self):
        while True:
            img_batch=[]
            ground_truth_batch=[]
            random.shuffle(self.file_list)
            for idx in range(len(self.file_list)):    
                img_f,ground_truth=self.single_generate(img_path=self.file_list[idx][0],label_path=self.file_list[idx][1])
                
                if img_f is None or ground_truth is None:
                    continue
                
                img_batch.append(img_f)
                ground_truth_batch.append(ground_truth) 
                
                if self.DISPLAY:
                    anchors_t=self.get_anchor_info(img_wh=self.img_wh,anchors=self.anchors)
                    anchors_w=anchors_t[:,2]
                    anchors_h=anchors_t[:,3]
                    anchors_tl=anchors_t[:,:2]
                    step=anchors_t[:,-1]
                    
                    for i in range(ground_truth.shape[0]):
                        if ground_truth[i,-1]>0:
                            #############绘制anchor#################
                            anchor_cx=int(anchors_tl[i,0]+0.5)*step[i]
                            anchor_cy=int(anchors_tl[i,1]+0.5)*step[i]
                            anchor_w=int(anchors_w[i])
                            anchor_h=int(anchors_h[i])

                            anchor_x1=anchor_cx-anchor_w/2
                            anchor_y1=anchor_cy-anchor_h/2
                            anchor_x2=anchor_cx+anchor_w/2
                            anchor_y2=anchor_cy+anchor_h/2
                            cv2.rectangle(img,(int(anchor_x1),int(anchor_y1)),(int(anchor_x2),int(anchor_y2)),(255,255,255),1)
                            #################绘制groundtruth##################
                            gcx=ground_truth[i,0]
                            gcy=ground_truth[i,1]
                            gw=ground_truth[i,2]
                            gh=ground_truth[i,3]
                            
                            gx1=gcx-gw/2
                            gy1=gcy-gh/2
                            gx2=gcx+gw/2
                            gy2=gcy+gh/2
                            
                            cv2.rectangle(img,(int(gx1),int(gy1)),(int(gx2),int(gy2)),(0,0,255),1)
                    cv2.imshow('test',img)
                    cv2.waitKey()
                
                if len(img_batch)==self.batch_size:
                    yield np.array(img_batch).astype(np.float32) if len((np.array(img_batch).astype(np.float32)).shape)==4 else np.expand_dims(np.array(img_batch).astype(np.float32),axis=-1),np.array(ground_truth_batch).astype(np.float32)
                    ground_truth_batch=[]
                    img_batch=[]
                    self.obj_idx=0
    
    def gen_tfrecord(self):
        tfrecord_file = '/home/adam/yolo/yolo/data/train.tfrecord'
        with tf.io.TFRecordWriter(tfrecord_file) as writer:
            file_list=self.file_load(imgs_path=self.imgs_path,labels_path=self.labels_path,label_file_type=self.label_file_type)
            mixup_img_files=self.traversal_files(self.mixup_imgs_path)
            random.shuffle(file_list)
            for idx in range(len(file_list)):  
                print(idx)  
                img=cv2.imread(file_list[idx][0])
                if img is None:
                    continue
                labels=self.label_analyse(file_list[idx][1])
                
                if self.ENHENCEMENTABLE:
                    ###masic
                    if random.random()<0.2:
                        img_list=[]
                        label_list=[]
                        random_samples=random.sample(file_list,3)
                        for random_sample in random_samples:
                            img_masic=cv2.imread(random_sample[0])
                            if img_masic is None:
                                break
                            img_list.append(img_masic)
                            label_list.append(self.label_analyse(random_sample[1]))
                        img_list.append(img)
                        label_list.append(labels)
                        if len(img_list)==4:
                            img,labels=Mosaic(img_list,label_list,self.img_wh)
                    if random.random()<0.3:
                        img,labels=random_cut(img,labels)
                    # if random.random()<0.2:
                    #     img,labels=random_flip(img,labels)
                    if random.random()<0.15:
                        img=gasuss_noise(img)
                    if random.random()<0.15:
                        img=sp_noise(img,prob=0.001)
                    if random.random()<0.15:
                        ksize=[3,5,7]
                        ks_index=random.randint(0,2)
                        img=cv2.GaussianBlur(img,ksize=(ksize[ks_index],ksize[ks_index]),sigmaX=0,sigmaY=0)
                    if random.random()<0.08:
                        random_mixup_img=cv2.imread(random.sample(mixup_img_files,1)[0])
                        if random_mixup_img is not None:
                            img=mixup(img,random_mixup_img)
                #----------------------------img normalize----------------------------#
                w_ratio=self.img_wh[0]/img.shape[1]
                h_ratio=self.img_wh[1]/img.shape[0]
                img=cv2.resize(img,self.img_wh)
                img_f=img.astype(np.float32)
                img_f-=127.5
                img_f/=127.5
                for i in range(len(labels)):
                    for j in range(0,4,2):
                        labels[i][j]*=w_ratio
                        labels[i][j+1]*=h_ratio
                    for k in range(5,5+2*face_landmark_num,2):
                        labels[i][k]*=w_ratio
                        labels[i][k+1]*=h_ratio
                    self.obj_idx+=1
                    labels[i].insert(0,self.obj_idx)
                #-----------------------------------------------------------------------#
                ground_truth=self.generate_gt(gt_labels=labels,img_wh=self.img_wh)
                feature = {
                        'image': tf.train.Feature(bytes_list=tf.train.BytesList(value=[img_f.tostring()])),
                        'label': tf.train.Feature(bytes_list=tf.train.BytesList(value=[ground_truth.tostring()]))
                        }
                example = tf.train.Example(features=tf.train.Features(feature=feature))
                writer.write(example.SerializeToString())
        print('tfrecord files generate done!')
            
if __name__=='__main__':
    data_gen=data_loader(imgs_path=imgs_path,labels_path=labels_path,mixup_imgs_path=mixup_imgs_path,img_wh=img_wh,anchors=anchors,batch_size=batch_size,label_file_type='xml',ENHENCEMENTABLE=True,DISPLAY=False)
    data_gen.gen_tfrecord()