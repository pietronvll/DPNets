# modified from https://github.com/erichson/koopmanAE/blob/master/driver.py

import argparse
import json

from dpnetstorch.model_CAE import *
from dpnetstorch.train_CAE import *
from read_dataset import load_data_from_name

#==============================================================================
# Training settings
#==============================================================================
parser = argparse.ArgumentParser(description='PyTorch Example')
#
parser.add_argument('--use_cpu', type=bool, default=False, metavar='N', help='force to use cpu')

parser.add_argument('--model', type=str, default='koopmanAE', metavar='N', help='model')
#
parser.add_argument('--alpha', type=int, default='1',  help='model width')
#
parser.add_argument('--exp_dir', type=str, default='../../exps/others/exps_pendulum/', metavar='N', help='dataset')
# parser.add_argument('--dataset', type=str, default='flow_noisy', metavar='N', help='dataset')
parser.add_argument('--dataset', type=str, default='pendulum', metavar='N', help='dataset')
parser.add_argument('--high_dim', type=bool, default=True, metavar='N', help='project data to hgh dim (64)')
#
parser.add_argument('--theta', type=float, default=2.4,  metavar='N', help='angular displacement')
#
parser.add_argument('--noise', type=float, default=0.0,  metavar='N', help='noise level')
#
parser.add_argument('--lr', type=float, default=1e-2, metavar='N', help='learning rate (default: 0.01)')
#
parser.add_argument('--wd', type=float, default=0.0, metavar='N', help='weight_decay (default: 0.0)')
#
parser.add_argument('--epochs', type=int, default=1, metavar='N', help='number of epochs to train (default: 600)')
#
parser.add_argument('--batch', type=int, default=64, metavar='N', help='batch size (default: 64)')
#
parser.add_argument('--batch_test', type=int, default=200, metavar='N', help='batch size  for test set (default: 200)')
#
parser.add_argument('--plotting', type=bool, default=True, metavar='N', help='number of epochs to train (default: 10)')
#
parser.add_argument('--lamb', type=float, default='1',  help='balance between reconstruction and prediction loss')
#
parser.add_argument('--nu', type=float, default='1e-1',  help='tune backward loss')
#
parser.add_argument('--eta', type=float, default='1e-2',  help='tune consistent loss')
#
parser.add_argument('--steps', type=int, default='8',  help='steps for learning forward dynamics')
#
parser.add_argument('--steps_back', type=int, default='8',  help='steps for learning backwards dynamics')
#
parser.add_argument('--bottleneck', type=int, default=21,  help='size of bottleneck layer')
#
# parser.add_argument('--lr_update', type=int, nargs='+', default=[1000, 4000], help='decrease learning rate at these epochs')
parser.add_argument('--lr_update', type=int, nargs='+', default=[30, 200, 400, 500], help='decrease learning rate at these epochs')
#
parser.add_argument('--lr_decay', type=float, default='0.2',  help='PCL penalty lambda hyperparameter')
#
parser.add_argument('--backward', type=int, default=1, help='train with backward dynamics')
#
parser.add_argument('--init_scale', type=float, default=0.99, help='init scaling')
#
parser.add_argument('--gradclip', type=float, default=0.05, help='gradient clipping')
#
parser.add_argument('--pred_steps', type=int, default='1000',  help='prediction steps')
#
parser.add_argument('--seed', type=int, default='0',  help='seed value')
#



args = parser.parse_args()

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.cuda.manual_seed(args.seed)
torch.manual_seed(args.seed)
np.random.seed(args.seed)
set_seed(args.seed)
device = get_device(cpu=args.use_cpu)



#******************************************************************************
# Create folder to save results
#******************************************************************************
name = '' if args.backward==0 else 'back_'
hd_str = '_hd' if args.high_dim else ''
folder = args.exp_dir + f"{name}{args.dataset}{hd_str}_noise{args.noise}_bott{args.bottleneck}_alpha{args.alpha}_epochs{args.epochs}_seed{args.seed}"
create_directory(folder)

# Replace sys.stdout with Tee object
sys.stdout = Tee(folder + '/output.log')
print_bash_command(os.path.basename(__file__), args)

with open(folder + "/args.json", "w") as f:
    json.dump(vars(args), f)


train_loader, Xtrain, Xtest, Xtrain_clean, Xtest_clean, m, n =\
    load_data_from_name(args.dataset, args.steps, args.batch, device,
                        **dict(noise=args.noise, theta=args.theta,high_dim=args.high_dim))

#==============================================================================
# Model
#==============================================================================
print(Xtrain.shape)
model = koopmanAE(m, n, args.bottleneck, args.steps, args.steps_back, args.alpha, args.init_scale)
print('koopman')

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
model, optimizer, epoch_hist = train(model, train_loader,
                    lr=args.lr, weight_decay=args.wd, lamb=args.lamb, num_epochs = args.epochs,
                    learning_rate_change=args.lr_decay, epoch_update=args.lr_update,
                    nu = args.nu, eta = args.eta, backward=args.backward, steps=args.steps, steps_back=args.steps_back,
                    gradclip=args.gradclip, device=device)

torch.save(model.state_dict(), folder + '/model'+'.pkl')
w, v = model.get_koopman_eigendec()

print('Modulus of eigenvalues:', np.abs(w))

results, errors = evaluate_predictions(model, Xtest[:-1], Xtest_clean[1:], pred_steps=args.pred_steps, device=device,
                                       m=m, n=n)


save_results(results, folder)
print_errors(errors, folder)

if args.plotting:
    plot_results(errors, folder)
    plot_eigenvalues(w, folder)