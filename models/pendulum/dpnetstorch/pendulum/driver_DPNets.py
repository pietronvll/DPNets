import argparse
import json

from dpnetstorch.train_DPNets import *
from read_dataset import load_data_from_name

#==============================================================================
# Training settings
#==============================================================================
parser = argparse.ArgumentParser(description='DPNets Pendulum')
#
parser.add_argument('--use_cpu', action="store_true", default=False, help='force to use cpu')
#
parser.add_argument('--alpha', type=int, default='2',  help='model width')
#
parser.add_argument('--dataset', type=str, default='pendulum', metavar='N', help='dataset')
#
parser.add_argument('--exp_dir', type=str, default='../../exps/others/exps_pendulum/', metavar='N', help='dataset')

parser.add_argument('--high_dim', action="store_true", default=True, help='project data to hgh dim (64)')
#
parser.add_argument('--theta', type=float, default=2.4,  metavar='N', help='angular displacement')
#
parser.add_argument('--noise', type=float, default=.0,  metavar='N', help='noise level')
#
parser.add_argument('--lr', type=float, default=5e-3, metavar='N', help='learning rate (default: 0.01)')
#
parser.add_argument('--wd', type=float, default=0.0, metavar='N', help='weight_decay (default: 0.0)')
#
parser.add_argument('--epochs', type=int, default=1, metavar='N', help='number of epochs to train (default: 600)')
parser.add_argument('--log_interval', type=int, default=200)
#
parser.add_argument('--batch', type=int, default=599, metavar='N', help='batch size (default: 64)')
#
parser.add_argument('--batch_test', type=int, default=200, metavar='N', help='batch size  for test set (default: 200)')
#
parser.add_argument('--plotting', action="store_true", default=True, help='number of epochs to train (default: 10)')
#
parser.add_argument('--steps', type=int, default='1',  help='steps for learning forward dynamics')
#
parser.add_argument('--bottleneck', type=int, default='21',  help='size of bottleneck layer')
#
parser.add_argument('--lr_update', type=int, nargs='+', default=[10000000], help='decrease learning rate at these epochs')
# parser.add_argument('--lr_update', type=int, nargs='+', default=[600], help='decrease learning rate at these epochs')
#
parser.add_argument('--lr_decay', type=float, default='0.5',  help='PCL penalty lambda hyperparameter')
#
parser.add_argument('--gradclip', type=float, default=None, help='gradient clipping')
#
parser.add_argument('--pred_steps', type=int, default='1000',  help='prediction steps')
#
parser.add_argument('--P_loss_mode', type=str, default='S_reg',  help='loss mode')
#
parser.add_argument('--lamb', type=float, default=1.,  help='regularization param for P loss')
#
parser.add_argument('--inv_mode', type=str, default='regularize',  help='pseudoinverse regularization mode (regularize, trunc)')
#
parser.add_argument('--prediction_mode', type=str, default='onestep',  help='prediction mode')
#
parser.add_argument('--remove_mean', action="store_true", default=False,  help='remove the mean when computing covariance')
#
parser.add_argument('--concat_input', action="store_true", default=False,  help='concat input to learned features')
#
parser.add_argument('--concat_ones', action="store_true", default=True,  help='concat input to learned features')
#
parser.add_argument('--seed', type=int, default=0,  help='seed value')


args = parser.parse_args()

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.cuda.manual_seed(args.seed)
torch.manual_seed(args.seed)
np.random.seed(args.seed)
set_seed(args.seed)
device = get_device(cpu=args.use_cpu)

print_bash_command(os.path.basename(__file__), args)


#******************************************************************************
# Create folder to save results
#******************************************************************************
hd_str = '_hd' if args.high_dim else ''
exp_name = f"DPNets_{args.dataset}{hd_str}_noise{args.noise}_bott{args.bottleneck}_lm{args.P_loss_mode}_pm{args.prediction_mode}" \
           f"_alpha{args.alpha}_ci_{args.concat_input}_epochs{args.epochs}_lr{args.lr}_concones{args.concat_ones}_seed{args.seed}"
folder = args.exp_dir + exp_name
create_directory(folder)


# Replace sys.stdout with Tee object
sys.stdout = Tee(folder + '/output.log')

print_bash_command(os.path.basename(__file__), args)

with open(folder + "/args.json", "w") as f:
    json.dump(vars(args), f)

bottleneck = args.bottleneck if not args.concat_ones else args.bottleneck-1

train_loader, Xtrain, Xtest, Xtrain_clean, Xtest_clean, m, n =\
    load_data_from_name(args.dataset, args.steps, args.batch, device,
                        **dict(noise=args.noise, theta=args.theta,high_dim=args.high_dim))



#==============================================================================
# Model
#==============================================================================
print(Xtrain.shape)
model = DPNet(m, n, bottleneck, args.alpha, concat_ones=args.concat_ones,
              remove_mean=args.remove_mean, concat_input=args.concat_input,
              prediction_mode=args.prediction_mode)

print('DPNets')

#model = torch.nn.DataParallel(model)
model = model.to(device)


#==============================================================================
# Model summary
#==============================================================================
print('**** Setup ****')
print('Total params: %.4fM' % (sum(p.numel() for p in model.parameters())/1000000.0))
print('Total params: %.4fk' % (sum(p.numel() for p in model.parameters())/1000.0))
print('************')
print(model)


#==============================================================================
# Start training
#==============================================================================
model, optimizer, train_results, best_model_dict = train_DPNet(model, train_loader, train_set = [Xtrain[:-1].to(device), Xtrain[1:].to(device)],
                                                               lr=args.lr, weight_decay=args.wd, lamb=args.lamb, num_epochs = args.epochs,
                                                               learning_rate_change=args.lr_decay, epoch_update=args.lr_update,
                                                               gradclip=args.gradclip, remove_mean=args.remove_mean, mode=args.P_loss_mode,
                                                               log_interval=args.log_interval, device=device, validation_loader=[(Xtest[:-1], Xtest_clean[1:])],
                                                               folder=folder, mode_inv=args.inv_mode)

save_results(train_results, folder)

for name, prefix, model_epoch, eval_model in (('Final', '', args.epochs, model),
                                              ('Best', 'best_', best_model_dict['best_epoch'],  best_model_dict['best_model'])):
    print(f'Evaluating {name} model (epoch={model_epoch})')

    w, v = eval_model.get_koopman_eigendec()

    print('Eigenvalues:', w)

    results, errors = evaluate_predictions(eval_model, Xtest[:-1], Xtest_clean[1:], pred_steps=args.pred_steps, device=device,
                                           m=m, n=n, random_seq=False)

    results = {f"{prefix}{k}": v for k, v in results.items()}
    errors = {f"{prefix}{k}": v for k, v in errors.items()}

    save_results(results, folder)
    print_errors(errors, folder)

    if args.plotting:
        plot_results(errors, folder)
        plot_eigenvalues(w, folder, prefix=prefix)
