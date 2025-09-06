import imp
from xmlrpc.client import boolean
import tensorflow as tf
from tensorflow.keras import layers
from utils.cfg import *
import numpy as np

def yolov8(input_shape,class_num,width_multiplier:float=1,depth_multiplier:float=3):
    def get_feature_map(inputs,step:int):
        feature_map_col=tf.reshape(tf.range(0,(tf.shape(inputs)[1]//step)*(tf.shape(inputs)[2]//step),dtype=tf.float32),shape=[tf.shape(inputs)[1]//step,tf.shape(inputs)[2]//step])%(tf.shape(inputs)[1]//step)
        feature_map_row=tf.reshape(tf.range(0,(tf.shape(inputs)[1]//step)*(tf.shape(inputs)[2]//step),dtype=tf.float32),shape=[tf.shape(inputs)[1]//step,tf.shape(inputs)[2]//step])/(tf.shape(inputs)[2]//step)

        return tf.expand_dims(tf.concat([tf.expand_dims(feature_map_col,-1),tf.expand_dims(feature_map_row,axis=-1)],axis=-1),axis=0)

    def SiLU(inputs):
        return inputs*tf.math.sigmoid(inputs)

    def dw(inputs,filters,kernel_size,strides):
        outputs=layers.Conv2D(filters=filters*2,kernel_size=(1,1),strides=(1,1),padding='same')(inputs)
        outputs=layers.BatchNormalization()(outputs)
        outputs=SiLU(outputs)
        outputs=layers.DepthwiseConv2D(kernel_size=kernel_size,strides=strides,padding='same')(outputs)
        outputs=layers.BatchNormalization()(outputs)
        outputs=SiLU(outputs)
        outputs=layers.Conv2D(filters=filters,kernel_size=(1,1),strides=(1,1),padding='same')(outputs)
        return outputs
    
    def CBS(inputs,filters,kernel_size,strides,padding:str='same',DW:boolean=False):
        if DW:
            if kernel_size!=(1,1):
                outputs=dw(inputs=inputs,filters=filters,kernel_size=kernel_size,strides=strides)
            else:
                outputs=layers.Conv2D(filters=filters,kernel_size=kernel_size,strides=strides,padding=padding)(inputs)
        else:
            outputs=layers.Conv2D(filters=filters,kernel_size=kernel_size,strides=strides,padding=padding)(inputs)
        outputs=layers.BatchNormalization()(outputs)
        outputs=SiLU(outputs)
        return outputs

    def SPPF(inputs):
        outputs_1=CBS(inputs=inputs,filters=inputs.shape[-1],kernel_size=(1,1),strides=(1,1),padding='valid')
        outputs_2=layers.MaxPool2D(pool_size=(3,3),strides=(1,1),padding='same')(outputs_1)
        outputs_3=layers.MaxPool2D(pool_size=(3,3),strides=(1,1),padding='same')(outputs_2)
        outputs_4=layers.MaxPool2D(pool_size=(3,3),strides=(1,1),padding='same')(outputs_3)
        output_concat=layers.concatenate([outputs_1,outputs_2,outputs_3,outputs_4],axis=-1)

        return CBS(inputs=output_concat,filters=output_concat.shape[-1],kernel_size=1,strides=(1,1),padding='valid')

    def BottleNeck(inputs,kernel_size,strides,padding:str='same',shortcut:boolean=False):
        CBS_1=CBS(inputs=inputs,filters=inputs.shape[-1]//2,kernel_size=kernel_size,strides=strides)
        CBS_2=CBS(inputs=CBS_1,filters=inputs.shape[-1],kernel_size=kernel_size,strides=strides)

        if shortcut:
            return layers.Add([inputs,CBS_2])
        else:
            return CBS_2
    
    def C2f(inputs,shortcut,bottle_neck_num):
        CBS_1=CBS(inputs=inputs,filters=inputs.shape[-1],kernel_size=(1,1),strides=(1,1),padding='valid')
        split_1=CBS_1[:,:,:,:CBS_1.shape[-1]//2]
        split_2=CBS_1[:,:,:,CBS_1.shape[-1]//2:]
        bottle_neck=split_1
        concat=layers.concatenate([split_1,split_2],axis=-1)
        for _ in range(bottle_neck_num):
            bottle_neck=BottleNeck(inputs=bottle_neck,kernel_size=(3,3),strides=(1,1),padding='same',shortcut=shortcut)
            concat=layers.concatenate([concat,bottle_neck],axis=-1)
        return CBS(inputs=concat,filters=inputs.shape[-1],kernel_size=(1,1),strides=(1,1),padding='valid')
    
    def FPN(inputs_1,inputs_2,inputs_3):
        dconv_1=layers.Conv2DTranspose(filters=inputs_1.shape[-1],kernel_size=(3,3),strides=(2,2),padding='same')(inputs)
        concat_1=layers.concatenate([dconv_1,inputs_2],axis=-1)
        C2f_1=C2f(inputs=concat_1,shortcut=False,bottle_neck_num=3*depth_multiplier)
        dconv_2=layers.Conv2DTranspose(filters=C2f_1.shape[-1]//2,kernel_size=(3,3),strides=(2,2),padding='same')(C2f_1)
        concat_2=layers.concatenate([dconv_2,inputs_3],axis=-1)
        C2f_2=C2f(inputs=concat_2,shortcut=False,bottle_neck_num=3*depth_multiplier)

        return inputs_1,C2f_1,C2f_2

    def PAN(inputs_1,inputs_2,inputs_3):
        CBS_1=CBS(inputs=inputs_1,filters=inputs_1.shape[-1],kernel_size=(3,3),strides=(2,2),padding='same')
        concat_1=layers.concatenate([CBS_1,inputs_2],axis=-1)
        C2f_1=C2f(inputs=concat_1,shortcut=False,bottle_neck_num=3*depth_multiplier)
        CBS_2=CBS(inputs=C2f_1,filters=C2f_1.shape[-1],kernel_size=(3,3),strides=(2,2),padding='same')
        concat_2=layers.concatenate([CBS_2,inputs_3],axis=-1)
        C2f_2=C2f(inputs=concat_2,shortcut=False,bottle_neck_num=3*depth_multiplier)

        return inputs_1,C2f_1,C2f_2
    
    def HEAD(inputs,feature_pixel_size,feature_map):
        ###bounding box
        CBS_1_1=CBS(inputs=inputs,filters=inputs.shape[-1],kernel_size=(3,3),strides=(1,1),padding='same')
        CBS_1_2=CBS(inputs=CBS_1_1,filters=CBS_1_1.shape[-1],kernel_size=(3,3),strides=(1,1),padding='same')
        boxes=layers.Softmax(layers.Conv2D(filters=4*16,kernel_size=(1,1),strides=(1,1),padding='valid')(CBS_1_2),axis=-1)
        boxes=tf.reshape(boxes,shape=[tf.shape(boxes)[0],tf.shape(boxes)[1],tf.shape(boxes)[2],4,16])*tf.cast(tf.range(0,16),dtype=tf.float32)
        boxes=tf.squeeze(tf.reduce_sum(boxes,axis=-1),axis=-1)*tf.constant([feature_pixel_size],dtype=tf.float32)
        boxes[:,:,:,:2]=-boxes[:,:,:,:2]+feature_map
        boxes[:,:,:,2:]=boxes[:,:,:,2:]+feature_map
        ###classification
        CBS_2_1=CBS(inputs=inputs,filters=inputs.shape[-1],kernel_size=(3,3),strides=(1,1),padding='same')
        CBS_2_2=CBS(inputs=CBS_2_1,filters=CBS_2_1.shape[-1],kernel_size=(3,3),strides=(1,1),padding='same')
        clses=layers.Activation('sigmoid')(layers.Conv2D(filters=class_num,kernel_size=(1,1),strides=(1,1),padding='valid')(CBS_2_2))
        ###face key points
        CBS_2_1=CBS(inputs=inputs,filters=inputs.shape[-1],kernel_size=(3,3),strides=(1,1),padding='same')
        CBS_2_2=CBS(inputs=CBS_2_1,filters=CBS_2_1.shape[-1],kernel_size=(3,3),strides=(1,1),padding='same')
        face_landmark=layers.Activation('sigmoid')(layers.Conv2D(filters=2*face_landmark_num,kernel_size=(1,1),strides=(1,1),padding='valid')(CBS_2_2))
        ###head posture
        CBS_2_1=CBS(inputs=inputs,filters=inputs.shape[-1],kernel_size=(3,3),strides=(1,1),padding='same')
        CBS_2_2=CBS(inputs=CBS_2_1,filters=CBS_2_1.shape[-1],kernel_size=(3,3),strides=(1,1),padding='same')
        head_posture_rpy_clses=layers.Softmax(layers.Conv2D(filters=3*head_angle//head_angle_bin,kernel_size=(1,1),strides=(1,1),padding='valid')(CBS_2_2),axis=-1)
        head_posture_rpy_clses=tf.reshape(head_posture_rpy_clses,shape=[tf.shape(head_posture_rpy_clses)[0],tf.shape(head_posture_rpy_clses)[1],\
                                                                        tf.shape(head_posture_rpy_clses)[2],3,head_angle//head_angle_bin])
        head_posture_rpy_vals=tf.squeeze(tf.reduce_sum(head_posture_rpy_clses*tf.cast(tf.range(0,head_angle//head_angle_bin),dtype=tf.float32)*3.0,axis=-1),axis=-1)-head_angle/2.0
        ###concatenate
        concat=layers.concatenate([boxes,clses,face_landmark,head_posture_rpy_clses,head_posture_rpy_vals],axis=-1)
        concat=tf.reshape(concat,shape=[tf.shape(concat)[0],tf.shape(concat)[1]*tf.shape(concat)[2],tf.shape(concat)[-1]])
        return concat,tf.reshape(head_posture_rpy_clses,shape=[tf.shape(head_posture_rpy_clses)[0],\
                                                               tf.shape(head_posture_rpy_clses)[1]*tf.shape(head_posture_rpy_clses)[2],3,head_angle//head_angle_bin])

    inputs=layers.Input(shape=input_shape)

    CBS_1=CBS(inputs=inputs,filters=64*width_multiplier,kernel_size=(3,3),strides=(2,2),padding='same')
    CBS_2=CBS(inputs=CBS_1,filters=128*width_multiplier,kernel_size=(3,3),strides=(2,2),padding='same')
    C2f_1=C2f(inputs=CBS_2,shortcut=True,bottle_neck_num=3*depth_multiplier)
    CBS_3=CBS(inputs=C2f_1,filters=256*width_multiplier,kernel_size=(3,3),strides=(2,2),padding='same')
    C2f_2=C2f(inputs=CBS_3,shortcut=True,bottle_neck_num=6*depth_multiplier)
    CBS_4=CBS(inputs=C2f_2,filters=512*width_multiplier,kernel_size=(3,3),strides=(2,2),padding='same')
    C2f_3=C2f(inputs=CBS_4,shortcut=True,bottle_neck_num=6*depth_multiplier)
    CBS_5=CBS(inputs=C2f_3,filters=512*width_multiplier,kernel_size=(3,3),strides=(2,2),padding='same')
    C2f_4=C2f(inputs=CBS_5,shortcut=True,bottle_neck_num=3*depth_multiplier)
    sppf=SPPF(inputs=C2f_4)

    fpn_1,fpn_2,fpn_3=FPN(sppf,C2f_3,C2f_2)
    pan_1,pan_2,pan_3=PAN(fpn_3,fpn_2,fpn_1)

    head_1,head_posture_rpy_clses_1=HEAD(pan_1,feature_pixel_size=8,feature_map=get_feature_map(inputs,8))
    head_2,head_posture_rpy_clses_2=HEAD(pan_2,feature_pixel_size=16,feature_map=get_feature_map(inputs,16))
    head_3,head_posture_rpy_clses_3=HEAD(pan_3,feature_pixel_size=32,feature_map=get_feature_map(inputs,32))

    concat=layers.concatenate([head_1,head_2,head_3],axis=1)
    head_posture_rpy_clses=layers.concatenate([head_posture_rpy_clses_1,head_posture_rpy_clses_2,head_posture_rpy_clses_3],axis=1)

    return tf.keras.models.Model(inputs=inputs,outputs=[concat,head_posture_rpy_clses])

##################################loss########################################
def loss(gt,pre):
    Decimal=1e-6
    cls_num=len(class_dict)

    def smooth_l1_loss(y_true,y_pred):
        diff=y_pred-y_true
        diff=tf.where(tf.math.abs(diff)<1,0.5*diff**2,tf.math.abs(diff)-0.5)
        return diff
    
    def CIOU_Loss(pre_bbox,gt_bbox):
        pre_loc_cx=(pre_bbox[:,2]+pre_bbox[:,0])/2
        pre_loc_cy=(pre_bbox[:,3]+pre_bbox[:,1])/2
        pre_loc_w=pre_bbox[:,2]-pre_bbox[:,0]
        pre_loc_h=pre_bbox[:,3]-pre_bbox[:,1]
        
        gt_loc_cx=(gt_bbox[:,2]+gt_bbox[:,0])/2
        gt_loc_cy=(gt_bbox[:,3]+gt_bbox[:,1])/2
        gt_loc_w=gt_bbox[:,2]-gt_bbox[:,0]
        gt_loc_h=gt_bbox[:,3]-gt_bbox[:,1]
        
        mask=tf.where(gt_loc_w>0,1.,0.)
        
        distance_22=((pre_loc_cx-gt_loc_cx)**2+(pre_loc_cy-gt_loc_cy)**2)*mask
        
        intersection_ltx=tf.maximum(pre_bbox[:,0],gt_bbox[:,0])
        intersection_lty=tf.maximum(pre_bbox[:,1],gt_bbox[:,1])
        intersection_rbx=tf.minimum(pre_bbox[:,2],gt_bbox[:,2])
        intersection_rby=tf.minimum(pre_bbox[:,3],gt_bbox[:,3])
        intersection_area_t=(intersection_rbx-intersection_ltx)*(intersection_rby-intersection_lty)
        intersection_area=tf.where(intersection_area_t<=0,0.,intersection_area_t)
        
        pre_loc_area=pre_loc_w*pre_loc_h
        gt_loc_area=gt_loc_w*gt_loc_h
        
        union_area=pre_loc_area+gt_loc_area-intersection_area
        
        iou=intersection_area/(union_area+Decimal)
        
        minimum_bounding_rectangle_ltx=tf.minimum(pre_bbox[:,0],gt_bbox[:,0])
        minimum_bounding_rectangle_lty=tf.minimum(pre_bbox[:,1],gt_bbox[:,1])
        minimum_bounding_rectangle_rbx=tf.maximum(pre_bbox[:,2],gt_bbox[:,2])
        minimum_bounding_rectangle_rby=tf.maximum(pre_bbox[:,3],gt_bbox[:,3])
        distance_c2=((minimum_bounding_rectangle_ltx-minimum_bounding_rectangle_rbx)**2+(minimum_bounding_rectangle_lty-minimum_bounding_rectangle_rby)**2)*mask
        
        v=(4/3.1415926**2)*(tf.atan(gt_loc_w/(gt_loc_h+Decimal))-tf.atan(pre_loc_w/(pre_loc_h+Decimal)))**2
        
        loss=1-(iou-distance_22/(distance_c2+Decimal)-v**2/(1-iou+v+Decimal))
        # mean_loss=tf.reduce_sum(loss*mask)/(tf.reduce_sum(mask)+Decimal)
        return iou,loss
    
    pre_outs,pre_head_posture_rpy_clses=pre

    b,h,w=tf.shape(pre_outs)[0],tf.shape(pre_outs)[1],tf.shape(pre_outs)[2]
    
    gt_reshape=tf.reshape(gt,shape=(b*h,tf.shape(gt)[-1]))
    pre_reshape=tf.reshape(pre_outs,shape=(b*h,w))
    pre_head_posture_rpy_clses_reshape=tf.reshape(pre_head_posture_rpy_clses,shape=(b*h,3,head_angle//head_angle_bin))
        
    mask=tf.expand_dims(tf.where(gt_reshape[:,0]>0,1.,0),axis=-1)

    ###calculate ciou loss
    gt_bbox=gt_reshape[:,1:5]*mask
    pre_bbox=pre_reshape[:,0:4]*mask
    iou,ciou_loss=CIOU_Loss(pre_bbox=pre_bbox,gt_bbox=gt_bbox)
    ###generate one hot
    gt_obj_cls_one_hot=tf.cast(tf.one_hot(tf.cast(gt_reshape[:,5],tf.int32),cls_num),dtype=tf.float32)
    ###calculate positive score
    obj_cls_score=pre_reshape[:,5:5+cls_num]*gt_obj_cls_one_hot 
    obj_cls_score=tf.squeeze(tf.reduce_sum(obj_cls_score,axis=-1),axis=-1)
    ###focal loss
    obj_cls_loss=-0.25*((1-pre_reshape[:,5:5+cls_num])**2)*tf.math.log(pre_reshape[:,5:5+cls_num]+Decimal)*gt_obj_cls_one_hot-\
        0.25*(pre_reshape[:,5:5+cls_num]**2)*tf.math.log(1-pre_reshape[:,5:5+cls_num]+Decimal)*(1-gt_obj_cls_one_hot)
    ###face key point regression
    gt_face_landmark=gt_reshape[:,6:6+2*face_landmark_num]
    gt_face_landmark_mask=tf.where(gt_reshape[:,6:6+2*face_landmark_num]==-1,0.,1.)
    pre_face_landmark=pre_reshape[:,5+cls_num:5+cls_num+2*face_landmark_num]
    face_landmark_loss=smooth_l1_loss(gt_face_landmark,pre_face_landmark)*gt_face_landmark_mask
    ###head posture loss
    head_posture_mask=tf.expand_dims(tf.where(gt_reshape[:,5]==class_dict.index('face'),1.,0.),axis=-1)
    gt_head_posture_cls_roll_one_hot=tf.cast(tf.one_hot(tf.cast(gt_reshape[:,6+2*face_landmark_num],tf.int32),head_angle//head_angle_bin),dtype=tf.float32)
    gt_head_posture_cls_pitch_one_hot=tf.cast(tf.one_hot(tf.cast(gt_reshape[:,7+2*face_landmark_num],tf.int32),head_angle//head_angle_bin),dtype=tf.float32) 
    gt_head_posture_cls_yaw_one_hot=tf.cast(tf.one_hot(tf.cast(gt_reshape[:,8+2*face_landmark_num],tf.int32),head_angle//head_angle_bin),dtype=tf.float32)

    gt_head_posture_cls_rpy_one_hot=tf.concat([gt_head_posture_cls_roll_one_hot,gt_head_posture_cls_pitch_one_hot,gt_head_posture_cls_yaw_one_hot],axis=-1)
    gt_head_posture_cls_rpy_one_hot=tf.reshape(gt_head_posture_cls_rpy_one_hot,shape=[tf.shape(gt_head_posture_cls_rpy_one_hot)[0],3,head_angle//head_angle_bin])
    head_posture_cls_loss=(0.25*((1-pre_head_posture_rpy_clses_reshape)**2)*tf.math.log(pre_head_posture_rpy_clses_reshape+Decimal)*gt_head_posture_cls_rpy_one_hot-\
                            0.25*(pre_head_posture_rpy_clses_reshape**2)*tf.math.log(1-pre_head_posture_rpy_clses_reshape+Decimal)*(1-gt_head_posture_cls_rpy_one_hot))*\
                                head_posture_mask
    
    gt_head_posture_val=gt_reshape[:,9+2*face_landmark_num:]
    pre_head_posture_val=pre_reshape[:,5+cls_num+2*face_landmark_num:]
    head_posture_val_loss=smooth_l1_loss(gt_head_posture_val,pre_head_posture_val)*head_posture_mask
    ###dynamic selection of positive samples
    choose_objs=tf.zeros(shape=[tf.shape(pre_reshape)[0],],dtype=tf.float32)
    objs=gt_reshape[:,0]
    max_obj_num=tf.reduce_max(objs)
    for i in tf.range(1,max_obj_num+1):
        obj_mask=tf.where(gt_reshape[:,0]==i,1.,0.)
        obj_score=obj_cls_score*iou*obj_mask
        top_k_obj_score_indeces=tf.expand_dims(tf.math.top_k(obj_score,topk).indices,axis=-1)
        tf.scatter_nd(indices=top_k_obj_score_indeces,updates=tf.ones(shape=[tf.shape(top_k_obj_score_indeces)[0],],dtype=tf.float32),shape=tf.shape(choose_objs))
    
    valid_ciou_loss=tf.reduce_sum(ciou_loss*choose_objs)
    valid_obj_cls_loss=tf.reduce_sum(obj_cls_loss*tf.expand_dims(choose_objs,axis=-1))
    valid_face_landmark_loss=tf.reduce_sum(face_landmark_loss*tf.expand_dims(choose_objs,axis=-1))
    valid_head_posture_cls_loss=tf.reduce_sum(head_posture_cls_loss*tf.expand_dims(choose_objs,axis=-1))
    valid_head_posture_val_loss=tf.reduce_sum(head_posture_val_loss*tf.expand_dims(choose_objs,axis=-1))

    total_loss=valid_ciou_loss+valid_obj_cls_loss+valid_face_landmark_loss+valid_head_posture_cls_loss+valid_head_posture_val_loss

    return total_loss