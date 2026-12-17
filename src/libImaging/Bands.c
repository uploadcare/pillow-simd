/*
 * The Python Imaging Library
 * $Id$
 *
 * stuff to extract and paste back individual bands
 *
 * history:
 * 1996-03-20 fl   Created
 * 1997-08-27 fl   Fixed putband for single band targets.
 * 2003-09-26 fl   Fixed getband/putband for 2-band images (LA, PA).
 *
 * Copyright (c) 1997-2003 by Secret Labs AB.
 * Copyright (c) 1996-1997 by Fredrik Lundh.
 *
 * See the README file for details on usage and redistribution.
 */

#include "Imaging.h"

/**
 * Extract a single band from imIn into a newly allocated single-band image.
 *
 * Contract: imIn is read-only and the returned image is a newly allocated result.
 */
Imaging
ImagingGetBand(Imaging imIn, int band) {
    Imaging imOut;
    int x, y;
    __m128i shuffle_mask;

    /* Check arguments */
    if (!imIn || imIn->type != IMAGING_TYPE_UINT8) {
        return (Imaging)ImagingError_ModeError();
    }

    if (band < 0 || band >= imIn->bands) {
        return (Imaging)ImagingError_ValueError("band index out of range");
    }

    /* Shortcuts */
    if (imIn->bands == 1) {
        return ImagingCopy(imIn);
    }

    /* Special case for LXXA etc */
    if (imIn->bands == 2 && band == 1) {
        band = 3;
    }

    imOut = ImagingNewDirty(IMAGING_MODE_L, imIn->xsize, imIn->ysize);
    if (!imOut) {
        return NULL;
    }

    shuffle_mask = _mm_set_epi8(
        -1,-1,-1,-1, -1,-1,-1,-1, -1,-1,-1,-1, 12+band,8+band,4+band,0+band);

    /* Extract band from image */
    // restrict safe: imIn is read-only, imOut is a fresh allocation.
    int xsize = imIn->xsize;
    int ysize = imIn->ysize;
    for (y = 0; y < ysize; y++) {
        UINT8 *restrict in = (UINT8 *)imIn->image[y];
        UINT8 *restrict out = imOut->image8[y];
        x = 0;
        for (; x < xsize - 3; x += 4) {
            __m128i source = _mm_loadu_si128((__m128i *) in);
            *((UINT32*) (out + x)) = _mm_cvtsi128_si32(
                _mm_shuffle_epi8(source, shuffle_mask));
            in += 16;
        }
        for (; x < xsize; x++) {
            out[x] = *(in + band);
            in += 4;
        }
    }

    return imOut;
}

/**
 * Splits imIn into its component bands.
 * The provided null Imaging pointers will be allocated
 * and filled with the individual bands, up to the number of bands in imIn.
 *
 * Contract: imIn is read-only.
 *
 * @param imIn  The input image.
 * @param bands An array of null pointers to the output band images.
 * @return      -1 in case of an error, 0 otherwise.
 */
int
ImagingSplit(Imaging imIn, Imaging bands[4]) {
    int i, j, x, y;

    /* Check arguments */
    if (!imIn || imIn->type != IMAGING_TYPE_UINT8) {
        (void)ImagingError_ModeError();
        return -1;
    }

    /* Shortcuts */
    if (imIn->bands == 1) {
        bands[0] = ImagingCopy(imIn);
        return 0;
    }

    for (i = 0; i < imIn->bands; i++) {
        bands[i] = ImagingNewDirty(IMAGING_MODE_L, imIn->xsize, imIn->ysize);
        if (!bands[i]) {
            for (j = 0; j < i; ++j) {
                ImagingDelete(bands[j]);
            }
            return -1;
        }
    }

    /* Extract bands from image */
    // restrict safe: imIn is read-only and each band is a distinct fresh
    // allocation, so none of in/out0..out3 alias each other.
    int xsize = imIn->xsize;
    int ysize = imIn->ysize;
    if (imIn->bands == 2) {
        for (y = 0; y < ysize; y++) {
            UINT8 *restrict in = (UINT8 *)imIn->image[y];
            UINT8 *restrict out0 = bands[0]->image8[y];
            UINT8 *restrict out1 = bands[1]->image8[y];
            x = 0;
            for (; x < xsize - 3; x += 4) {
                __m128i source = _mm_loadu_si128((__m128i *) in);
                source = _mm_shuffle_epi8(source, _mm_set_epi8(
                    15,11,7,3, 14,10,6,2, 13,9,5,1, 12,8,4,0));
                *((UINT32*) (out0 + x)) = _mm_cvtsi128_si32(source);
                *((UINT32*) (out1 + x)) = _mm_cvtsi128_si32(
                    _mm_srli_si128(source, 12));
                in += 16;
            }
            for (; x < xsize; x++) {
                out0[x] = in[0];
                out1[x] = in[3];
                in += 4;
            }
        }
    } else if (imIn->bands == 3) {
        for (y = 0; y < ysize; y++) {
            UINT8 *restrict in = (UINT8 *)imIn->image[y];
            UINT8 *restrict out0 = bands[0]->image8[y];
            UINT8 *restrict out1 = bands[1]->image8[y];
            UINT8 *restrict out2 = bands[2]->image8[y];
            x = 0;
            for (; x < xsize - 3; x += 4) {
                __m128i source = _mm_loadu_si128((__m128i *) in);
                source = _mm_shuffle_epi8(source, _mm_set_epi8(
                    15,11,7,3, 14,10,6,2, 13,9,5,1, 12,8,4,0));
                *((UINT32*) (out0 + x)) = _mm_cvtsi128_si32(source);
                *((UINT32*) (out1 + x)) = _mm_cvtsi128_si32(
                    _mm_srli_si128(source, 4));
                *((UINT32*) (out2 + x)) = _mm_cvtsi128_si32(
                    _mm_srli_si128(source, 8));
                in += 16;
            }
            for (; x < xsize; x++) {
                out0[x] = in[0];
                out1[x] = in[1];
                out2[x] = in[2];
                in += 4;
            }
        }
    } else {
        for (y = 0; y < ysize; y++) {
            UINT8 *restrict in = (UINT8 *)imIn->image[y];
            UINT8 *restrict out0 = bands[0]->image8[y];
            UINT8 *restrict out1 = bands[1]->image8[y];
            UINT8 *restrict out2 = bands[2]->image8[y];
            UINT8 *restrict out3 = bands[3]->image8[y];
            x = 0;
            for (; x < xsize - 3; x += 4) {
                __m128i source = _mm_loadu_si128((__m128i *) in);
                source = _mm_shuffle_epi8(source, _mm_set_epi8(
                    15,11,7,3, 14,10,6,2, 13,9,5,1, 12,8,4,0));
                *((UINT32*) (out0 + x)) = _mm_cvtsi128_si32(source);
                *((UINT32*) (out1 + x)) = _mm_cvtsi128_si32(
                    _mm_srli_si128(source, 4));
                *((UINT32*) (out2 + x)) = _mm_cvtsi128_si32(
                    _mm_srli_si128(source, 8));
                *((UINT32*) (out3 + x)) = _mm_cvtsi128_si32(
                    _mm_srli_si128(source, 12));
                in += 16;
            }
            for (; x < xsize; x++) {
                out0[x] = in[0];
                out1[x] = in[1];
                out2[x] = in[2];
                out3[x] = in[3];
                in += 4;
            }
        }
    }

    return 0;
}

/**
 * Insert single-band imIn into `band` of imOut, in place.
 *
 * Contract: imIn and imOut MUST be distinct images and not alias each other.
 */
Imaging
ImagingPutBand(Imaging imOut, Imaging imIn, int band) {
    int x, y;

    /* Check arguments */
    if (!imIn || imIn->bands != 1 || !imOut) {
        return (Imaging)ImagingError_ModeError();
    }

    if (band < 0 || band >= imOut->bands) {
        return (Imaging)ImagingError_ValueError("band index out of range");
    }

    if (imIn->type != imOut->type || imIn->xsize != imOut->xsize ||
        imIn->ysize != imOut->ysize) {
        return (Imaging)ImagingError_Mismatch();
    }

    /* Shortcuts */
    if (imOut->bands == 1) {
        return ImagingCopy2(imOut, imIn);
    }

    /* Special case for LXXA etc */
    if (imOut->bands == 2 && band == 1) {
        band = 3;
    }

    /* Insert band into image */
    // restrict safe: imIn is single-band (bands verified 1),
    // imOut must be multi-band or we would have shortcut out above,
    // so they're distinct images with disparate buffers.
    int xsize = imIn->xsize;
    int ysize = imIn->ysize;
    for (y = 0; y < ysize; y++) {
        UINT8 *restrict in = imIn->image8[y];
        UINT8 *restrict out = (UINT8 *)imOut->image[y] + band;
        for (x = 0; x < xsize; x++) {
            *out = in[x];
            out += 4;
        }
    }

    return imOut;
}

/**
 * Fill a single band of imOut with a constant colour, in place.
 */
Imaging
ImagingFillBand(Imaging imOut, int band, int color) {
    int x, y;

    /* Check arguments */
    if (!imOut || imOut->type != IMAGING_TYPE_UINT8) {
        return (Imaging)ImagingError_ModeError();
    }

    if (band < 0 || band >= imOut->bands) {
        return (Imaging)ImagingError_ValueError("band index out of range");
    }

    /* Special case for LXXA etc */
    if (imOut->bands == 2 && band == 1) {
        band = 3;
    }

    color = CLIP8(color);

    /* Insert color into image */
    int xsize = imOut->xsize;
    int ysize = imOut->ysize;
    for (y = 0; y < ysize; y++) {
        UINT8 *restrict out = (UINT8 *)imOut->image[y] + band;
        for (x = 0; x < xsize; x++) {
            *out = (UINT8)color;
            out += 4;
        }
    }

    return imOut;
}

/**
 * Merge the caller-supplied bands[] into a newly allocated multi-band image.
 *
 * Contract: the bands[] inputs are read-only, and the output is newly allocated.
 */
Imaging
ImagingMerge(const ModeID mode, Imaging bands[4]) {
    int i, x, y;
    int bandsCount;
    Imaging imOut;
    Imaging firstBand;

    firstBand = bands[0];
    if (!firstBand) {
        return (Imaging)ImagingError_ValueError("wrong number of bands");
    }

    for (bandsCount = 0; bandsCount < 4; ++bandsCount) {
        if (!bands[bandsCount]) {
            break;
        }
    }
    for (i = 0; i < bandsCount; ++i) {
        if (bands[i]->bands != 1 || (bandsCount != 1 && bands[i]->pixelsize == 4)) {
            return (Imaging)ImagingError_ModeError();
        }
        if (bands[i]->xsize != firstBand->xsize ||
            bands[i]->ysize != firstBand->ysize) {
            return (Imaging)ImagingError_Mismatch();
        }
    }

    imOut = ImagingNewDirty(mode, firstBand->xsize, firstBand->ysize);
    if (!imOut) {
        return NULL;
    }

    if (imOut->bands != bandsCount) {
        ImagingDelete(imOut);
        return (Imaging)ImagingError_ValueError("wrong number of bands");
    }

    if (bandsCount == 1) {
        return ImagingCopy2(imOut, firstBand);
    }

    // restrict safe: the input bands are read-only and imOut is a fresh
    // allocation, so none of in0..in3/out alias each other.
    int xsize = imOut->xsize;
    int ysize = imOut->ysize;
    if (imOut->bands == 2) {
        for (y = 0; y < ysize; y++) {
            UINT8 *restrict in0 = bands[0]->image8[y];
            UINT8 *restrict in1 = bands[1]->image8[y];
            UINT32 *restrict out = (UINT32 *)imOut->image32[y];
            for (x = 0; x < xsize; x++) {
                out[x] = MAKE_UINT32(in0[x], 0, 0, in1[x]);
            }
        }
    } else if (imOut->bands == 3) {
        for (y = 0; y < ysize; y++) {
            UINT8 *restrict in0 = bands[0]->image8[y];
            UINT8 *restrict in1 = bands[1]->image8[y];
            UINT8 *restrict in2 = bands[2]->image8[y];
            UINT32 *restrict out = (UINT32 *)imOut->image32[y];
            for (x = 0; x < xsize; x++) {
                out[x] = MAKE_UINT32(in0[x], in1[x], in2[x], 0);
            }
        }
    } else if (imOut->bands == 4) {
        for (y = 0; y < ysize; y++) {
            UINT8 *restrict in0 = bands[0]->image8[y];
            UINT8 *restrict in1 = bands[1]->image8[y];
            UINT8 *restrict in2 = bands[2]->image8[y];
            UINT8 *restrict in3 = bands[3]->image8[y];
            UINT32 *restrict out = (UINT32 *)imOut->image32[y];
            for (x = 0; x < xsize; x++) {
                out[x] = MAKE_UINT32(in0[x], in1[x], in2[x], in3[x]);
            }
        }
    }

    return imOut;
}
