clc;
clear all;
if ~isdeployed
addpath('help');
end
 
system('perl help\\wav2raw.pl');
system('perl help\\get_scp_raw.pl');
system('perl help\\get_lsp.pl');
system('perl help\\get_scp_lsp.pl');

expansion_frames=7;
lsp_dim=257;
mfcc_dim=93;
all_dim=lsp_dim+mfcc_dim;
output_frames_num=lsp_dim+mfcc_dim;
load('config\timit_115NT_7SNRs_each190utts_noisy_lspANDmfcc93b40_be_random_linux_global_mv.mat');
m_global_mean=mean(global_mean(1:lsp_dim));
m_global_var=mean(global_var(1:lsp_dim));

for epoch=50:1:50
weights=load('config\\se_weights50(TIMIT-16k-115NT-80H,ReLU-F6NAT-hid2500-bMFCC93-Mel40-DropoutV0.1H0.1-2out0.8S0.2N-energyN,epoch50,err46.51).mat');

noisy_lsp_list='scp\yqzu_lsp_16k_noisy.scp';
flsp=fopen(noisy_lsp_list);
tline=fgetl(flsp);
line_num=0;
while(tline~=-1)
    line_num=line_num+1;
    filename=regexp(tline,'(.+v_lsp)\\(.+)\.lsp','tokens');
    path=filename{1}{1};
    fname=filename{1}{2};

    [htkdata,nframes,sampPeriod,sampSize,paramKind]=readhtk_new(tline,'le');
    htkdata=htkdata';
    htkdata_noisy=htkdata;
    
    old_tline=tline;

raw_noisy_tline=strrep(tline,'.lsp','.raw'); 
    tline=old_tline;

        cmd=sprintf('help\\RAW2WAV.exe 1 16000 %s tmp\\noisy.wav',raw_noisy_tline);
    system(cmd);

    
    system('help\\HCopy.exe -C help\\config_mel40.mfcc tmp\\noisy.wav tmp\\noisy.mfcc');
        [htkdata_mfcc,nframes_mfcc,sampPeriod_mfcc,sampSize_mfcc,paramKind_mfcc]=readhtk_new('tmp\\noisy.mfcc','be');
    htkdata_mfcc=htkdata_mfcc';
    
    htkdata_in=[htkdata_noisy htkdata_mfcc];
    frame_expand(htkdata_in,expansion_frames); 

   out_noisy_tline=strrep(tline,'.lsp','.wav'); 
    old_tline=tline;


 sources=load('tmp\\input_lsp.txt');
    [hang,lie] = size(sources);
    noise=zeros(1,output_frames_num);
    for t=1:1:6
    noise=noise+htkdata_in(t,:);
    end

    noise=noise./6;
    for t=1:hang
        for d=(expansion_frames*output_frames_num+1):1:(expansion_frames*output_frames_num+output_frames_num)
        sources(t,d)=noise(1,d-expansion_frames*output_frames_num);
        end
    end
    
totnum=size(sources,1);
batchsize=1;
[hang,lie] = size(sources);
numbatches=floor(totnum/batchsize);

numdims  =  size(sources,2);
testbatchsources = zeros(batchsize, numdims, numbatches);

for b=1:numbatches
  testbatchsources(:,:,b) = sources((1+(b-1)*batchsize:b*batchsize), :);
end;

[N testnumdims testnumbatches]=size(testbatchsources);

data=zeros(testnumdims);
dataout=zeros(testnumbatches,lsp_dim*2+mfcc_dim);

data=zeros(nframes,expansion_frames*output_frames_num+output_frames_num);
gmbias=zeros(nframes,1);
for batch = 1:testnumbatches
  data(batch,:) = [testbatchsources(:,:,batch)];

noisy_dim=output_frames_num-mfcc_dim;
  mdata=data(batch,((expansion_frames-1)/2)*output_frames_num+1:1:((expansion_frames-1)/2)*output_frames_num+noisy_dim);
   m_mdata=mean(mdata);
if((m_mdata<=(m_global_mean+m_global_var/2))&(m_mdata>=(m_global_mean-m_global_var/2)))
    gmbias(batch)=0;
elseif((m_mdata<=(m_global_mean+m_global_var))&(m_mdata>(m_global_mean+m_global_var/2)))
    gmbias(batch)=m_mdata-(m_global_mean+m_global_var/2); 
elseif (m_mdata>(m_global_mean+m_global_var))
    gmbias(batch)  =  m_mdata-(m_global_mean+m_global_var);
 elseif((m_mdata<(m_global_mean-m_global_var/2))&(m_mdata>=(m_global_mean-m_global_var)))
    gmbias(batch)=m_mdata-(m_global_mean-m_global_var/2);  
else
   gmbias(batch)  = m_mdata-(m_global_mean-m_global_var);
end

    for i=1:expansion_frames*output_frames_num
        if((i>lsp_dim & i<=all_dim) || (i>(2*lsp_dim+1*mfcc_dim) & i<=2*all_dim) ||  (i>(3*lsp_dim+2*mfcc_dim) & i<=3*all_dim) || (i>(4*lsp_dim+3*mfcc_dim) & i<=4*all_dim) || (i>(5*lsp_dim+4*mfcc_dim) & i<=5*all_dim) || (i>(6*lsp_dim+5*mfcc_dim) & i<=6*all_dim) || (i>(7*lsp_dim+6*mfcc_dim) & i<=7*all_dim))
        data(batch,i) = ((data(batch,i)-global_mean(i)))/global_var(i);
        else
        data(batch,i) = ((data(batch,i)-global_mean(i))-gmbias(batch))/global_var(i);    
        end
    end;
    for i=(expansion_frames*output_frames_num+1):1:(expansion_frames*output_frames_num+lsp_dim)
    data(batch,i) = (data(batch,i)-global_mean(i-expansion_frames*output_frames_num)-gmbias(batch))/global_var(i-expansion_frames*output_frames_num);
    end
       for i=(expansion_frames*output_frames_num+lsp_dim+1):1:(expansion_frames*output_frames_num+lsp_dim+mfcc_dim)
    data(batch,i) = (data(batch,i)-global_mean(i-expansion_frames*output_frames_num))/global_var(i-expansion_frames*output_frames_num);
    end
end

data=[data ones(nframes,1)];
  [size1,size2]=size(weights.w1);
  new_w1=[weights.w1(1:1:size1-1,:).*0.9;weights.w1(size1,:)];
  w1probs=data*new_w1;
  w1probs(w1probs<=0)=0;
  w1probs = [w1probs  ones(nframes,1)];

    [size1,size2]=size(weights.w2);
  new_w2=[weights.w2(1:1:size1-1,:).*0.9;weights.w2(size1,:)];
   w2probs=w1probs*new_w2;
   w2probs(w2probs<=0)=0;
  w2probs = [w2probs ones(nframes,1)];
  
    [size1,size2]=size(weights.w3);
  new_w3=[weights.w3(1:1:size1-1,:).*0.9;weights.w3(size1,:)];  
  w3probs=w2probs*new_w3;
  w3probs(w3probs<=0)=0;
  w3probs = [w3probs ones(nframes,1)];
  
    [size1,size2]=size(weights.w4);
  new_w4=[weights.w4(1:1:size1-1,:).*0.9;weights.w4(size1,:)];
  dataout = w3probs*new_w4;
  

for t=1:nframes
for i=1:1:(all_dim+lsp_dim)
dataout(t,i) = (dataout(t,i).*global_var(i)+global_mean(i));
end
end

dataout_p1=dataout(:,1:1:lsp_dim);
dataout_p2=dataout(:,all_dim+1:1:(all_dim+lsp_dim));


[frames,dims]=size(dataout_p1);
DNNenh_f=zeros(frames,dims);
irm=zeros(frames,dims);
for t=1:frames 
    for d=1:dims
irm(t,d)=sqrt(exp(dataout_p1(t,d))/(exp(dataout_p1(t,d))+exp(dataout_p2(t,d))));   
    end

end
for t=1:frames 
    for d=1:dims
    if(irm(t,d)>0.75)
    DNNenh_f(t,d) =( (dataout(t,d)+gmbias(t))+htkdata_noisy(t,d))/2;

    elseif(irm(t,d)<0.1)
          DNNenh_f(t,d)=dataout(t,d);
    else
         DNNenh_f(t,d)= (dataout(t,d)+gmbias(t)-1);
    end
    end
end

writeHTK_new('tmp\\out.htk', DNNenh_f, testnumbatches, 160000, lsp_dim*4, 9, 'le');
cmd=sprintf('help\\LogSpec2raw_16bit_withoutXF.exe %s %s tmp\\out.htk tmp\\info.txt tmp\\DNN_enh.raw -F RAW -fs 16',raw_noisy_tline,raw_noisy_tline);
system(cmd);

system('help\\Raw2Wav.exe 1 16000 tmp\\DNN_enh.raw tmp\\DNN_enh.wav');
cmd=sprintf('copy tmp\\DNN_enh.wav %s\\%s_DNNenh.wav',path,fname);
system(cmd);

tline=fgetl(flsp); 
end

end

