"""Fresh-candidate-only VQA/video dispatch; no installation into a running job."""
import torch

def candidate_video_class(strict_class,stock_class):
    if not issubclass(strict_class,stock_class):raise TypeError('strict/stock lineage')
    class MixedVideo(strict_class):
        def forward(self,*args,video_frames=None,video_mask=None,**kwargs):
            # Match the verified stock forward positional layout: state, actions
            # at offsets4,5. Do not infer VQA from missing/malformed video.
            actions=kwargs.get('actions',args[5] if len(args)>5 else None)
            if actions is None or actions.ndim!=3:raise ValueError('action shape')
            b=actions.shape[0]
            if b<1 or video_mask is None or video_mask.dtype!=torch.bool or video_mask.shape!=(b,):raise ValueError('explicit video task mask')
            if video_mask.any():
                # Preserve strict trajectory video validation and its fatal
                # exceptions, including OOM; never swallow or replace them.
                result=super().forward(*args,video_frames=video_frames,video_mask=video_mask,**kwargs)
                action,vlm,video,per_token,token_mask=result
                # Strict teacher returns a mean over real-video samples.
                # Restore full-batch weighting (VQA contributes zero), so ranks
                # with different task mixtures are not separately reweighted.
                video=video*(video_mask.sum().to(video.dtype)/b)
            else:
                if video_frames is not None:raise ValueError('pure VQA must not carry fabricated video')
                action,vlm,video,per_token,token_mask=stock_class.forward(self,*args,video_frames=None,video_mask=video_mask,**kwargs)
                if not torch.isfinite(video) or video.detach().item()!=0:raise ValueError('pure VQA video loss must be zero')
            if not torch.isfinite(video):raise ValueError('nonfinite video objective')
            return action,vlm,video,per_token,token_mask
    return MixedVideo
