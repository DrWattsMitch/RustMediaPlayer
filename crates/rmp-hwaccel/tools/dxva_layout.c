#include <windows.h>
#include <dxva.h>
#include <stddef.h>
#define CHECK(t, f, n) _Static_assert(offsetof(t, f) == n, #t "." #f);
_Static_assert(sizeof(DXVA_PicParams_H264) == 1040, "pp size");
_Static_assert(sizeof(DXVA_Qmatrix_H264) == 224, "qm size");
_Static_assert(sizeof(DXVA_Slice_H264_Short) == 10, "slice size");
CHECK(DXVA_PicParams_H264, CurrPic, 4)
CHECK(DXVA_PicParams_H264, num_ref_frames, 5)
CHECK(DXVA_PicParams_H264, wBitFields, 6)
CHECK(DXVA_PicParams_H264, bit_depth_luma_minus8, 8)
CHECK(DXVA_PicParams_H264, Reserved16Bits, 10)
CHECK(DXVA_PicParams_H264, StatusReportFeedbackNumber, 12)
CHECK(DXVA_PicParams_H264, RefFrameList, 16)
CHECK(DXVA_PicParams_H264, CurrFieldOrderCnt, 32)
CHECK(DXVA_PicParams_H264, FieldOrderCntList, 40)
CHECK(DXVA_PicParams_H264, pic_init_qs_minus26, 168)
CHECK(DXVA_PicParams_H264, ContinuationFlag, 171)
CHECK(DXVA_PicParams_H264, num_ref_idx_l1_active_minus1, 174)
CHECK(DXVA_PicParams_H264, FrameNumList, 176)
CHECK(DXVA_PicParams_H264, UsedForReferenceFlags, 208)
CHECK(DXVA_PicParams_H264, NonExistingFrameFlags, 212)
CHECK(DXVA_PicParams_H264, frame_num, 214)
CHECK(DXVA_PicParams_H264, log2_max_frame_num_minus4, 216)
CHECK(DXVA_PicParams_H264, redundant_pic_cnt_present_flag, 226)
CHECK(DXVA_PicParams_H264, slice_group_change_rate_minus1, 228)
CHECK(DXVA_PicParams_H264, SliceGroupMap, 230)
CHECK(DXVA_Slice_H264_Short, SliceBytesInBuffer, 4)
CHECK(DXVA_Slice_H264_Short, wBadSliceChopping, 8)
