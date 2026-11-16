from setuptools import setup
from glob import glob
package_name = 'faisal_obs_mpc'
setup(name=package_name, version='1.7.0', packages=[package_name],
      data_files=[('share/ament_index/resource_index/packages', ['resource/'+package_name]),
                  ('share/'+package_name, ['package.xml', 'README.txt', 'BENCHMARKS.txt', 'THIRD_PARTY_LICENSE.txt']),
                  ('share/'+package_name+'/routes', glob('routes/*.csv')),
                  ('share/'+package_name+'/launch', glob('launch/*.py')),
                  ('share/'+package_name+'/config', glob('config/*.yaml')),
                  ('share/'+package_name+'/data', glob('data/*.npz')+glob('data/*.json'))],
      install_requires=['setuptools', 'numpy', 'numba>=0.59'], zip_safe=True,
      maintainer='Faisal Zahid', maintainer_email='faisal@example.com',
      description='Levine_obs sampled nonlinear steering MPC with live LiDAR protection', license='MIT',
      entry_points={'console_scripts': ['controller = '+package_name+'.attack_node:main', 'baseline = '+package_name+'.controller_node:main']})
