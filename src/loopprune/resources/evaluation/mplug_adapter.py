"""The official ModelScope mPLUG inference path without unrelated OFA imports.

Preprocessing and decoding match MPlugPreprocessor and MPlugForAllTasks in
ModelScope 1.9.5. The generic VQA pipeline also imports OFA's audio modules.
"""
from pathlib import Path
import torch
from PIL import Image
from torchvision import transforms

class MPlugVQA:
    def __init__(self,model,device='gpu'):
        from modelscope.models.multi_modal.mplug import MPlug,MPlugConfig,CONFIG_NAME
        from modelscope.utils.constant import Tasks
        self.device=torch.device('cuda' if device=='gpu' else device)
        config=MPlugConfig.from_yaml_file(str(Path(model)/CONFIG_NAME))
        self.model=MPlug.from_pretrained(str(model),task=Tasks.visual_question_answering).to(self.device).eval()
        self.tokenizer=self.model.tokenizer
        self.transform=transforms.Compose([
            transforms.Resize((config.image_res,config.image_res),interpolation=Image.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.48145466,0.4578275,0.40821073),std=(0.26862954,0.26130258,0.27577711)),
        ])

    @torch.no_grad()
    def __call__(self,data):
        image=data['image']
        if isinstance(image,(str,Path)):image=Image.open(image)
        image=self.transform(image.convert('RGB')).unsqueeze(0).to(self.device)
        question=self.tokenizer(data['question'].lower(),padding='max_length',truncation=True,
                                max_length=25,return_tensors='pt').to(self.device)
        topk_ids,_=self.model(image,question,train=False)
        return {'text':self.tokenizer.decode(topk_ids[0][0],skip_special_tokens=True)}
