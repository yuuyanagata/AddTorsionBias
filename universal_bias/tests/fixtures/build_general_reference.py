#!/usr/bin/python3
"""Make a synthetic public-format GRRM interchange fixture (not Gaussian data)."""

import hashlib
import json
from pathlib import Path


def main():
    directory = Path(__file__).resolve().parent
    symbols = ['O', 'O', 'H', 'H']
    coordinates = [[0.,0.,-.7], [0.,0.,.7], [.96,0.,-.95], [0.,.96,.95]]
    dimension = 12
    gradient = [.001*(index+1) for index in range(dimension)]
    hessian = [[.02+.001*row if row == column else .0001*(row+column)
                for column in range(dimension)] for row in range(dimension)]
    output = 'CALC = FREQUENCY\nRESULTS\nCURRENT COORDINATE\n'
    output += ''.join('%s %.12f %.12f %.12f\n' % (symbol,*xyz)
                      for symbol,xyz in zip(symbols,coordinates))
    output += ('ENERGY = -150.000000000000 0.125000000000 0.250000000000\n'
               '= 0.500000000000 0.750000000000 1.000000000000\n'
               'S**2 = 0.123456789012\nGRADIENT\n')
    output += ''.join('%.12E\n' % value for value in gradient)
    output += 'DIPOLE = 0.123456789012 0.234567890123 0.345678901234\nHESSIAN\n'
    for block in range(0,dimension,5):
        for row in range(block,dimension):
            output += ''.join('%16.9E' % hessian[row][column]
                              for column in range(block,min(block+5,row+1)))+'\n'
    output += 'DIPOLE DERIVATIVES\n' + '0.100000000000 0.200000000000 0.300000000000\n'*dimension
    output += 'POLARIZABILITY\n0.100000000000\n0.200000000000 0.300000000000\n0.400000000000 0.500000000000 0.600000000000\n'
    path = directory/'general_interface_reference.rrm'
    path.write_bytes(output.encode('ascii'))
    expected = {'kind':'synthetic GRRM public general-interface format; not a Gaussian calculation',
                'authority':'GRRM23 general-interface five-column Hessian format; synthetic numerical record',
                'energy_hartree':-150., 'symbols':symbols, 'coords_angstrom':coordinates,
                'gradient_hartree_bohr':gradient, 'hessian_hartree_bohr2':hessian,
                'sha256':hashlib.sha256(output.encode('ascii')).hexdigest()}
    (directory/'general_interface_reference.json').write_text(json.dumps(expected,indent=2,sort_keys=True)+'\n')


if __name__ == '__main__':
    main()
