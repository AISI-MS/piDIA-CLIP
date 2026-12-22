from .PairwiseInfoNCEBCELoss import PairwiseInfoNCEBCELoss


class LossFactory:
    @staticmethod
    def create_loss(args):
        expected = PairwiseInfoNCEBCELoss.__name__
        if args.get_config('Loss', 'function', expected) != expected:
            raise ValueError(f'Incompatible loss in legacy configuration, expected {expected}')
        return PairwiseInfoNCEBCELoss(args)
