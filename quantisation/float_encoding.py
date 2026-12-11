# import global libraries
import numpy as np

def encode_to_float_bitstring(array: np.ndarray, exponent_bits: int, exponent_bias: int, mantissa_bits: int) -> np.ndarray:
    ''' Quantises a float value to the specified exponent and mantissa bits '''
    output_array = np.empty(array.shape, dtype=object)

    for idx in np.ndindex(array.shape):
        value = array[idx]
    
        # define float format
        sign_bits       = 1

        # handle zero case
        if value == 0.0:
            output_array[idx] = '0' * (sign_bits + exponent_bits + mantissa_bits)
            continue
        
        # extract data
        sign            = "1" if value < 0 else "0"
        abs_value       = abs(value)

        # calculate exponent & mantissa
        true_exponent   = int(np.floor(np.log2(abs_value)))   
        true_mantissa   = abs_value / (2.0 ** true_exponent)          # note that mantissa will fall between [1,2)
        max_mantissa    = 2.0 ** mantissa_bits
        scaled_mantissa = int(np.round((true_mantissa - 1.0) * max_mantissa))     # scale mantissa to [0, max_mantissa). Subtract 1.0 to remove leading 1. 
        
        # handle mantissa overflow (induced by scaled_mantissa rounding)
        if scaled_mantissa >= max_mantissa:
            true_exponent   += 1
            scaled_mantissa  = 0          

        biased_exponent = true_exponent + exponent_bias

        # clamp exponent to allowable range
        max_exponent    = (2**exponent_bits) - 1   # "take 1, shift it left by exponent_bits, and subtract 2" for our max exponent (14)
        min_exponent    = 1
        biased_exponent = max(min(biased_exponent, max_exponent), min_exponent)

        # pack the bits
        bitstring       = ''
        bitstring      += sign
        if exponent_bits > 0:
            bitstring      += format(biased_exponent, f'0{exponent_bits}b')
        if mantissa_bits > 0:
            bitstring      += format(scaled_mantissa, f'0{mantissa_bits}b')
        
        # store output
        output_array[idx] = bitstring
    
    return output_array


def decode_from_float_bitstring(bitstring_array: np.ndarray, exponent_bits: int, exponent_bias: int, mantissa_bits: int) -> np.ndarray:
    ''' Dequantises a bitstring to the specified float value '''
    value_array = np.empty(bitstring_array.shape, dtype=float)
    for idx in np.ndindex(bitstring_array.shape):
        bitstring = bitstring_array[idx]
    
        sign_bits = 1

        # extract bitstrings
        sign_bitstring        = bitstring[0 : sign_bits]
        exponent_bitstring    = bitstring[sign_bits : sign_bits + exponent_bits]
        mantissa_bitstring    = bitstring[sign_bits + exponent_bits : sign_bits + exponent_bits + mantissa_bits]

        # extract bits
        sign = int(sign_bitstring, 2)
        
        if exponent_bitstring == '':
            biased_exponent = 0
        else:    
            biased_exponent = int(exponent_bitstring, 2)
        
        if mantissa_bitstring == '':
            scaled_mantissa = 0
        else:
            scaled_mantissa = int(mantissa_bitstring, 2)

        # handle zero case #TODO: make sure this is included in encoding
        if biased_exponent == 0 and scaled_mantissa == 0:
            value_array[idx] = 0.0
            continue

        # calculate final value
        true_exponent   = biased_exponent - exponent_bias
        true_mantissa   = 1.0 + (scaled_mantissa / (2.0 ** mantissa_bits))
        value           = (-1)**sign * true_mantissa * (2.0 ** true_exponent)

        # store output
        value_array[idx] = value

    return value_array